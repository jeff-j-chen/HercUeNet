"""A fine-tuned Studio checkpoint on a region of the whole-scroll PHerc0257 HerculeX sheet (hf broekzak/herculex_sheets, PHerc0257-hx6, tifxyz in
_ves_tmp/hx6_0257/tifxyz). The sheet renders at 9.362 um (1 px = 1 voxel, 16 px per grid step); a region is rendered in column blocks straight from the
level-0 CT (HTTP bricks), as the 28-layer ph257_hx_* renders: normals negated, layers -8.5..+6.5 (= zarr[5:21] of the 28-layer render, surface at index 8),
predicted by utils/predict_studio.py in .venv-studio (stride 64 + Hann).
-> output/studio_257_hx6/<run>_<step>/r<r0>-<r1>_c<c0>-<c1>/prob_u8.npy (probability x 255, [(r1-r0)*16, (c1-c0)*16]) and prob_u8.png
   python3 utils/studio_257_hx6.py --rows 380 685 --cols 12288 12544 [--checkpoint ...] [--block-cols 128]   (grid units; rows 0..1316, cols 0..62992)"""
import argparse
import subprocess
import sys
import tempfile
import time
import urllib3
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
import tifffile
import torch

from utils.match_roldrop_257 import VOL_BASE_L0, build_gpu_brick_atlas, fetch_bricks, needed_bricks_for_strip, sample_from_atlas_gpu

SHEET = REPO / "_ves_tmp" / "hx6_0257" / "tifxyz"
STEP = 16


def render_block(grids, r0, r1, c0, c1, http, layers=16):
    """uint8 [layers, (r1-r0)*16, (c1-c0)*16] planes of the grid block (zeros outside the sheet), or None when it holds no surface.
    layers=16: zarr[5:21] of the 28-layer render (offsets -8.5..+6.5, Studio's input); layers=28: the whole render (-13.5..+13.5, what the trainers read)."""
    X, Y, Z, NX, NY, NZ = (np.asarray(g[r0:r1 + 1, c0:c1 + 1]) for g in grids)
    V = (X > 0) & (Y > 0) & (Z > 0)
    if V[:-1, :-1].mean() < 0.01:
        return None
    need = needed_bricks_for_strip(X, Y, Z, V, 0, V.shape[0], 1.0, margin_vox_l0=12.0)
    cache = {}
    fetch_bricks(http, VOL_BASE_L0, need, cache, workers=64)
    atlas, lut = build_gpu_brick_atlas(need, cache, device="cuda", grid_shape=(160, 72, 72))
    nx, ny, nz = -NX, -NY, -NZ
    back = 1.0 if layers == 16 else 0.0  # the 16 centred offsets (-7.5..+7.5) start one voxel further back
    stack, _ = sample_from_atlas_gpu(X - back * nx, Y - back * ny, Z - back * nz, nx, ny, nz, V, atlas, lut, level_scale=1.0, layers=layers, out_step_vox=1.0)
    planes = torch.clamp(torch.round(stack), 0, 255).to(torch.uint8)[:, :-1, :-1].cpu().numpy()
    del atlas, stack
    torch.cuda.empty_cache()
    return planes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs=2, required=True)
    ap.add_argument("--cols", type=int, nargs=2, required=True)
    ap.add_argument("--checkpoint", default=str(REPO / "models/studio/mix28_257_boot/step_000500.safetensors"))
    ap.add_argument("--block-cols", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    (r0, r1), (c0, c1) = args.rows, args.cols
    ckpt = Path(args.checkpoint)
    out = REPO / "output" / "studio_257_hx6" / f"{ckpt.parent.name}_{ckpt.stem}" / f"r{r0}-{r1}_c{c0}-{c1}"
    out.mkdir(parents=True, exist_ok=True)
    grids = [tifffile.imread(str(SHEET / f"{k}.tif"), aszarr=False) for k in ("x", "y", "z", "nx", "ny", "nz")]
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    result = np.lib.format.open_memmap(out / "prob_u8.npy", mode="w+", dtype=np.uint8, shape=((r1 - r0) * STEP, (c1 - c0) * STEP))
    for b0 in range(c0, c1, args.block_cols):
        b1 = min(c1, b0 + args.block_cols)
        start = time.time()
        planes = render_block(grids, r0, r1, b0, b1, http)
        if planes is None:
            print(f"[skip] cols {b0}-{b1}: no surface", flush=True)
            continue
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            np.save(f"{tmp}/planes16.npy", planes)
            subprocess.run([str(REPO / ".venv-studio/bin/python"), str(REPO / "utils/predict_studio.py"), "--input", f"{tmp}/planes16.npy",
                            "--output", f"{tmp}/prob.npy", "--checkpoint", str(ckpt), "--batch-size", str(args.batch_size)], check=True)
            prob = np.load(f"{tmp}/prob.npy")
        result[:, (b0 - c0) * STEP:(b1 - c0) * STEP] = np.rint(prob * 255).astype(np.uint8)
        result.flush()
        print(f"[done] cols {b0}-{b1} {prob.shape} mean {prob.mean():.3f} {time.time() - start:.0f}s", flush=True)
    cv2.imwrite(str(out / "prob_u8.png"), np.asarray(result))


if __name__ == "__main__":
    main()
