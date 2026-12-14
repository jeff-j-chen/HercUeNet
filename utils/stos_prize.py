"""stos (3D ink U-Net, scrollprize/stos) on the PHerc0257 prize sheet, run natively on the segment from the 9.362 um CT.
The CT is read from the local raw-zarr mirror (utils/stos_mirror_chunks.py), mapped through a CDF-match LUT (utils/stos_lut.py), and trilinearly UPSAMPLED by --upsample
(default 4: 9.362 um -> 2.34 um, the scale of the scrolls stos was trained on) inside each 128^3 model window. Windows are axis-aligned cubes on a (side/2)-step grid, only those that
hold a mesh point; the ink logit is read at every dense mesh point (1 point per render pixel) plus at --offsets voxels along the surface normal, Gaussian-window blended as stos/infer.py.
Output (--out): prob_f16.npy [T, h, w] (T = number of normal offsets, 0 where the sheet is not seen), prob.npy (the offset-0 map, float32 [H, W] of the whole render's pixel grid), prob_mean.npy (mean over the offsets) and meta.json.
   python3 utils/stos_prize.py --out DIR [--checkpoint ...] [--lut _ves_tmp/stos/lut_pool.npy] [--region R0 R1 C0 C1] [--upsample 4] [--offsets -4 4]"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "_ves_tmp" / "stos"
sys.path.insert(0, str(ROOT / "shim"))
sys.path.insert(0, str(REPO / "_ves_tmp" / "villa_stos" / "vesuvius" / "src"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(REPO))
from utils import stos_geometry as geometry
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint, sample_field

MESH = REPO / "tifxyz" / "prizesheet_12_3_flatboi"
MASK = REPO / "masks" / "extras" / "prizesheet_12_3_flatboi.png"
VOLUME = ROOT / "vol257" / "0"
STEP_PX = 20  # render pixels per mesh node (tifxyz scale 0.05)


def load_volume_box(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """uint8 [hi-lo] native-voxel box (zyx) assembled from the local chunk files; missing chunks are 0."""
    out = np.zeros(tuple(int(v) for v in hi - lo), np.uint8)
    c_lo, c_hi = lo // 128, (hi - 1) // 128
    for cz in range(c_lo[0], c_hi[0] + 1):
        for cy in range(c_lo[1], c_hi[1] + 1):
            for cx in range(c_lo[2], c_hi[2] + 1):
                path = VOLUME / str(cz) / str(cy) / str(cx)
                if not path.is_file():
                    continue
                chunk = np.fromfile(path, np.uint8).reshape(128, 128, 128)
                g0 = np.array([cz, cy, cx]) * 128
                a, b = np.maximum(g0, lo), np.minimum(g0 + 128, hi)
                out[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]] = chunk[a[0] - g0[0]:b[0] - g0[0], a[1] - g0[1]:b[1] - g0[1], a[2] - g0[2]:b[2] - g0[2]]
    return out


def dense_mesh(region):
    """positions [h, w, 3] (zyx, native voxels) and unit normals of the render pixels of region = (r0, r1, c0, c1) and their validity mask: exactly the render's own pixel -> voxel
    mapping (utils/stos_geometry.py), so a pixel here is the same pixel as in the render, the label and every 2D prediction."""
    r0, r1, c0, c1 = region
    position, normal, valid = geometry.prize_geometry()
    return position[r0:r1, c0:c1], normal[r0:r1, c0:c1], valid[r0:r1, c0:c1]


@torch.no_grad()
def run(args) -> None:
    device = torch.device("cuda")
    model, _ = load_checkpoint(args.checkpoint, weights=args.weights, device=device)
    model.eval()
    side, stride, U = model.config.view_side, model.config.field_stride, args.upsample
    if side % U:
        raise SystemExit("--upsample must divide the model window side")
    native = side // U  # native voxels spanned by one window
    step = native // 2  # window grid step (native voxels): 50% overlap, as stos/infer.py
    reach = float(side - stride)
    half, sigma = (side - 1) / 2.0, side / 8.0
    offsets = torch.arange(args.offsets[0], args.offsets[1] + 1, dtype=torch.float32, device=device) * args.offset_step
    T = len(offsets)

    height, width = cv2.imread(str(MASK), cv2.IMREAD_GRAYSCALE).shape
    region = args.region or [0, height, 0, width]
    r0, r1, c0, c1 = region
    position, normal, mask = dense_mesh(region)
    h, w = mask.shape
    flat_index = np.flatnonzero(mask.ravel())
    P = position.reshape(-1, 3)[flat_index].astype(np.float64)
    N = normal.reshape(-1, 3)[flat_index].astype(np.float32)
    del position, normal
    n_points = len(P)
    print(f"[stos] region {region}: {n_points} mesh points, offsets {offsets.tolist()}, upsample {U}, window {native} native vx, step {step}", flush=True)

    margin = int(np.ceil(args.offsets[1] * args.offset_step)) + 4
    lo = np.floor(P.min(0)).astype(np.int64) - margin - 2 * step - 4
    hi = np.ceil(P.max(0)).astype(np.int64) + margin + native + 4
    lo = np.maximum(lo, 0)
    start = time.time()
    volume = load_volume_box(lo, hi)
    print(f"[stos] CT box {volume.shape} loaded in {time.time() - start:.0f}s", flush=True)
    lut = torch.from_numpy(np.load(args.lut).astype(np.float32)).to(device) / 255.0

    cell = np.floor(P / step).astype(np.int64)
    cell_min = cell.min(0)
    span = cell.max(0) - cell_min + 3
    pack = lambda c: ((c[..., 0] * span[1]) + c[..., 1]) * span[2] + c[..., 2]
    keys = pack(cell - cell_min + 1)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    unique_cells = np.unique(cell - cell_min + 1, axis=0)
    shifts = np.array([[dz, dy, dx] for dz in (-1, 0) for dy in (-1, 0) for dx in (-1, 0)])
    windows = np.unique(np.concatenate([unique_cells + s for s in shifts]), axis=0)
    corner_offsets = np.array([[dz, dy, dx] for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)])
    left = np.stack([np.searchsorted(sorted_keys, pack(windows + c), side="left") for c in corner_offsets], 1)
    right = np.stack([np.searchsorted(sorted_keys, pack(windows + c), side="right") for c in corner_offsets], 1)
    print(f"[stos] {len(windows)} windows", flush=True)

    # fixed sampling grid: up-res voxel i of a window <-> native coordinate origin + i / U; the crop starts 1 voxel before the origin
    crop = native + 3
    axis = (1.0 + torch.arange(side, dtype=torch.float32, device=device) / U) * 2.0 / (crop - 1) - 1.0
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij")[::-1], -1)[None]

    total = torch.zeros(n_points, T, dtype=torch.float32, device=device)
    weight_sum = torch.zeros(n_points, T, dtype=torch.float32, device=device)
    P_t = torch.from_numpy(P)
    N_t = torch.from_numpy(N)
    use_autocast = args.precision == "bfloat16"
    start = time.time()
    for b in range(0, len(windows), args.batch):
        batch = windows[b:b + args.batch]
        origins = (batch - 1 + cell_min) * step  # native zyx of each window start
        crops = np.stack([volume[(o[0] - 1 - lo[0]):(o[0] - 1 - lo[0] + crop), (o[1] - 1 - lo[1]):(o[1] - 1 - lo[1] + crop), (o[2] - 1 - lo[2]):(o[2] - 1 - lo[2] + crop)] for o in origins])
        raw = torch.from_numpy(crops).to(device)
        packed = torch.stack([lut[raw.long()] * (raw > 0), (raw > 0).float()], 1)
        sampled = F.grid_sample(packed, grid.expand(len(batch), -1, -1, -1, -1), mode="bilinear", align_corners=True)
        valid = sampled[:, 1] > 0.999
        ct = torch.where(valid, sampled[:, 0], 0.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
            field = model(ct, valid, None if args.spacing is None else torch.full((len(batch),), args.spacing, dtype=torch.float64, device=device))
        field = field.float()
        for k in range(len(batch)):
            index = np.concatenate([order[left[b + k, c]:right[b + k, c]] for c in range(8) if right[b + k, c] > left[b + k, c]])
            if len(index) == 0:
                continue
            idx = torch.from_numpy(index).to(device)
            p = P_t[index].to(device, torch.float64)
            n = N_t[index].to(device)
            origin = torch.from_numpy(origins[k]).to(device, torch.float64)
            q = (p[:, None, :] - origin) + offsets[None, :, None].double() * n[:, None, :].double()  # [Q, T, 3] native, relative to the window start
            vox = (q * U).float()
            inside = ((vox >= 0) & (vox <= reach)).all(-1)
            feat = sample_field(field[k], vox.reshape(-1, 3).clamp(0, reach), stride)
            logit = ink_logits(model.ink, feat).view(-1, T)
            gauss = torch.exp(-((vox - half) ** 2).sum(-1) / (2 * sigma ** 2)) * inside
            total[idx] += gauss * logit
            weight_sum[idx] += gauss
        if (b // args.batch) % 200 == 0:
            done = b + len(batch)
            rate = done / (time.time() - start)
            print(f"[stos] {done}/{len(windows)} windows, {rate:.1f}/s, eta {(len(windows) - done) / rate / 60:.0f} min", flush=True)

    seen = weight_sum > 0
    prob = torch.where(seen, torch.sigmoid((total / weight_sum.clamp_min(1e-12)).clamp(-40, 40)), torch.zeros_like(total)).cpu().numpy()
    out = np.zeros((T, h * w), np.float16)
    out[:, flat_index] = prob.T.astype(np.float16)
    out = out.reshape(T, h, w)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "prob_f16.npy", out)
    zero = int(np.argmin(np.abs(offsets.cpu().numpy())))
    full = np.zeros((height, width), np.float32)
    full[r0:r1, c0:c1] = out[zero].astype(np.float32)
    np.save(args.out / "prob.npy", full)
    mean = np.zeros((height, width), np.float32)
    mean[r0:r1, c0:c1] = out.astype(np.float32).mean(0)
    np.save(args.out / "prob_mean.npy", mean)
    (args.out / "meta.json").write_text(json.dumps({"checkpoint": str(args.checkpoint), "lut": str(args.lut), "upsample": U, "spacing": args.spacing, "offsets": offsets.cpu().tolist(), "region": region,
                                                    "windows": int(len(windows)), "seconds": round(time.time() - start, 1)}, indent=1))
    print(f"[stos] done in {time.time() - start:.0f}s -> {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "ckpt" / "stos-25.57m-linear-fs4.pt")
    ap.add_argument("--weights", default="teacher")
    ap.add_argument("--lut", type=Path, default=ROOT / "lut_pool.npy")
    ap.add_argument("--region", type=int, nargs=4, default=None, metavar=("R0", "R1", "C0", "C1"))
    ap.add_argument("--upsample", type=int, default=4)
    ap.add_argument("--offsets", type=int, nargs=2, default=[-4, 4], metavar=("LO", "HI"))
    ap.add_argument("--offset-step", type=float, default=1.0, help="native voxels per offset unit")
    ap.add_argument("--spacing", type=float, default=None, help="FiLM spacing input (default: stos' own 1.0); must match the one the checkpoint was fine-tuned with")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
