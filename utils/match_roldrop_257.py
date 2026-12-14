"""Match roldrop PHerc0257 letter crops/masks onto PHerc0257-hx5-20250821151750 and assemble 28-layer 9.362um training sheets.

Two-stage pipeline:
  1. screen: Sweep z-bands of hx5 using Level-1 CT (18.724um, 8x smaller) + GPU trilinear sampling + FP16 reader-v3,
             matching all 37 roldrop crops across all 8 D4 symmetries (mirror x 90-deg rotations) and scoring
             multi-letter constellation consistency per segment_id.
  2. build:  Verify top candidates per segment_id on Level-0 CT (9.362um) with exact reader-v3, render 28-layer
             9.362um zarrs (ves_zarrs2/ph257_hx_<idx>.zarr) + masks + flat depth-13 aliases (202612020100NN),
             register & transfer human-accepted letter masks (dilated_inklabels/) + crop-box train_masks/,
             compute exact 18-voxel 3D holdout exclusion masks against prizesheet257_12_1 (holdout_exclusion_reader/),
             and save a verification montage (output/roldrop_257_matches/montage.png).
"""
from __future__ import annotations

import sys
from pathlib import Path

# utils/platform.py shadows stdlib platform when run as a script
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
cv2.setNumThreads(1)
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
import urllib3
import zarr
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent
ROLDROP_DIR = REPO / "roldrop-letters-all-accepted-filtered-20261202-1554"
HX5_DIR = REPO / "_ves_tmp" / "hx5_0257" / "tifxyz"
HX6_DIR = REPO / "_ves_tmp" / "hx6_0257" / "tifxyz"
OUT_DIR = REPO / "output" / "roldrop_257_matches"
VERIFIED_JSON = OUT_DIR / "verified_matches.json"

VOL_BASE_L0 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0"
VOL_BASE_L1 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/1"
VOX_UM = 9.362
HX_STRIDE = 16  # Level-0 voxels per hx5/hx6 grid step
NODE_MM = HX_STRIDE * VOX_UM / 1000.0  # 0.149792 mm per grid step
EXCLUSION_RADIUS_VOX = 18.0
ALIAS_BASE = 20261202010000


def apply_sym(arr: np.ndarray, mir: int, rot: int) -> np.ndarray:
    out = arr[:, ::-1] if mir else arr
    if rot:
        out = np.rot90(out, rot)
    return np.ascontiguousarray(out)


def rotate_keep_center(arr: np.ndarray, deg_ccw: float, interp: int, border_val: float = 0.0) -> np.ndarray:
    if abs(deg_ccw) < 1e-4:
        return arr
    h, w = arr.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), float(deg_ccw), 1.0)
    return cv2.warpAffine(arr, M, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)


def vec_sym_angle_mm(dx_mm: float, dy_mm: float, mir: int, rot: int, da_deg: float = 0.0) -> tuple[float, float]:
    """Transform (dx_mm, dy_mm) from segment UV (x=col, y=row) into sheet (drow_mm, dcol_mm) under mir + CCW (90*rot + da)."""
    dr, dc = dy_mm, (-dx_mm if mir else dx_mm)
    ang = math.radians(90.0 * (rot % 4) + da_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    # CCW screen rotation in (row=down, col=right): (dr', dc') = (dr*cos - dc*sin, dr*sin + dc*cos)
    return dr * ca - dc * sa, dr * sa + dc * ca


def load_roldrop_items() -> list[dict]:
    items = []
    with open(ROLDROP_DIR / "letters.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for idx, r in enumerate(rows):
        bgr = cv2.imread(str(ROLDROP_DIR / r["crop"]))
        rgb = bgr[..., ::-1]
        valid = rgb[..., 2] > 127
        u16 = (rgb[..., 0].astype(np.uint16) << 8) | rgb[..., 1].astype(np.uint16)
        ink = (3.0 * (u16 / 65535.0 - 1.0 / 3.0)).astype(np.float32)
        fill_val = float(ink[valid].mean()) if valid.any() else 0.30
        ink = np.where(valid, ink, fill_val).astype(np.float32)
        mask = None
        if r["mask"]:
            mp = ROLDROP_DIR / r["mask"]
            if mp.is_file():
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127
        um = float(r["um_per_px"])
        seg_id = r["segment_id"]
        band_tag = "other"
        for b in ("s20mm-b01", "s20mm-b04", "s20mm-b05", "s20mm-b06", "s30mm-thin-b03", "hx5-"):
            if b in seg_id:
                band_tag = b
                break
        # Prebuild 4x coarse templates (37.448 um/px = 4 Level-0 px) for all 8 symmetries + (-10, 0, +10) deg
        scale_4x = um / (VOX_UM * 4.0)
        th4 = max(8, int(round(ink.shape[0] * scale_4x)))
        tw4 = max(8, int(round(ink.shape[1] * scale_4x)))
        tpl4_base = cv2.resize(ink, (tw4, th4), interpolation=cv2.INTER_AREA)
        val4_base = cv2.resize(valid.astype(np.float32), (tw4, th4), interpolation=cv2.INTER_AREA) > 0.5
        syms4 = {}
        for mir in (0, 1):
            for rot in range(4):
                t0_s = apply_sym(tpl4_base, mir, rot)
                v0_s = apply_sym(val4_base.astype(np.float32), mir, rot)
                rot_variants = []
                for da in (-10.0, 0.0, 10.0):
                    td = rotate_keep_center(t0_s, da, cv2.INTER_LINEAR, fill_val)
                    vd = rotate_keep_center(v0_s, da, cv2.INTER_LINEAR, 0.0) > 0.5
                    rot_variants.append((da, td, vd))
                syms4[(mir, rot)] = (t0_s, float((v0_s > 0.5).mean()), rot_variants)
        items.append({
            "idx": idx,
            "id": r["id"],
            "letter": r["letter"],
            "segment_id": seg_id,
            "band_tag": band_tag,
            "um_per_px": um,
            "cx_mm": float(r["cx_mm"]),
            "cy_mm": float(r["cy_mm"]),
            "w_mm": float(r["w_mm"]),
            "h_mm": float(r["h_mm"]),
            "rotate_deg": float(r["rotate_deg"] or 0.0),
            "mirror_csv": int(r["mirror"] or 0),
            "model": r["model"],
            "ink": ink,
            "valid": valid,
            "mask": mask,
            "syms4": syms4,
        })
    return items


def band_row_bounds(band_tag: str) -> tuple[int, int]:
    """Generous hx5 row search interval for each band_tag (verified via z(row) on hx5 + grown margin)."""
    # row 0 ~ z=18500 (173mm), row 300 ~ 15900 (149mm), row 450 ~ 13560 (127mm),
    # row 600 ~ 11170 (105mm), row 750 ~ 8850 (83mm), row 900 ~ 6440 (60mm), row 1050 ~ 4010 (38mm), row 1200 ~ 2470 (23mm)
    if band_tag == "s20mm-b06":
        return (260, 760)    # ~82..155 mm (generous around 100..120mm + large 60mm grows)
    if band_tag == "s20mm-b05":
        return (440, 880)    # ~64..128 mm (around 80..100mm + 60mm grows)
    if band_tag == "s20mm-b04":
        return (660, 1020)   # ~42..96 mm (around 60..80mm)
    if band_tag == "s30mm-thin-b03":
        return (560, 1020)   # ~42..110 mm (around 60..90mm)
    if band_tag == "s20mm-b01":
        return (1040, 1405)  # ~0..40 mm
    return (80, 1360)        # hx5-sheet-grow: anywhere on hx5


def load_reader_v3(device: str = "cuda"):
    from koine_machines.inference import infer as v_infer

    ckpt = str(REPO / "reader-v3" / "reader-v3.pth")
    payload = v_infer.load_checkpoint_payload(ckpt)
    cfg = v_infer.build_repo_training_model_bundle(payload, ckpt)
    model = cfg.model.to(device).eval()
    return model, v_infer


@torch.inference_mode()
def gpu_normalize_robust(patches: torch.Tensor) -> torch.Tensor:
    """Fast GPU batch equivalent of vesuvius normalize_robust on (B, 17, H, W) float32 patches."""
    B = patches.shape[0]
    sub = patches[:, :, ::8, ::8].reshape(B, -1)
    q = torch.quantile(sub, torch.tensor([0.01, 0.99], device=patches.device), dim=1)
    lo = q[0].view(B, 1, 1, 1)
    hi = q[1].view(B, 1, 1, 1)
    clipped = torch.clamp(patches, lo, hi)
    sub_c = clipped[:, :, ::8, ::8].reshape(B, -1)
    med = sub_c.median(dim=1).values.view(B, 1, 1, 1)
    mad = (sub_c - med.view(B, 1)).abs().median(dim=1).values.view(B, 1, 1, 1)
    scale = torch.clamp(1.4826 * mad, min=1e-2)
    return torch.nan_to_num((clipped - med) / scale, nan=0.0, posinf=0.0, neginf=0.0)


@torch.inference_mode()
def run_reader_gpu(model, v_infer, stack_gpu: torch.Tensor, patch: int = 384, stride: int = 256, batch_size: int = 24) -> torch.Tensor:
    """Tiled Hann-blended FP16 reader-v3 inference entirely on GPU. stack_gpu: (17, H, W) float32 -> (H, W) float32."""
    _, H, W = stack_gpu.shape
    device = stack_gpu.device
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * (torch.arange(patch, device=device, dtype=torch.float32) + 0.5) / patch)
    blend = wy[:, None] * wy[None, :]

    ys = sorted(set(list(range(0, max(1, H - patch + 1), stride)) + [max(0, H - patch)]))
    xs = sorted(set(list(range(0, max(1, W - patch + 1), stride)) + [max(0, W - patch)]))
    coords = []
    for y in ys:
        for x in xs:
            sub = stack_gpu[:, y:y + patch, x:x + patch]
            if float(sub.max()) > 0:
                coords.append((y, x))
    total = torch.zeros((H, W), device=device, dtype=torch.float32)
    weight = torch.zeros((H, W), device=device, dtype=torch.float32)
    if not coords:
        return total

    for start in range(0, len(coords), batch_size):
        part = coords[start:start + batch_size]
        batch = torch.zeros((len(part), 17, patch, patch), device=device, dtype=torch.float32)
        for i, (y, x) in enumerate(part):
            piece = stack_gpu[:, y:y + patch, x:x + patch]
            batch[i, :, :piece.shape[1], :piece.shape[2]] = piece
        normed = gpu_normalize_robust(batch).unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.float16):
            probs_t, _ = v_infer.logits_to_probabilities(model(normed), image_hw=(patch, patch), logged_resize=True)
        probs = probs_t[:, 0].float()
        for i, (y, x) in enumerate(part):
            hh, ww = min(patch, H - y), min(patch, W - x)
            total[y:y + hh, x:x + ww] += probs[i, :hh, :ww] * blend[:hh, :ww]
            weight[y:y + hh, x:x + ww] += blend[:hh, :ww]
    return torch.where(weight > 0, total / torch.clamp(weight, min=1e-6), torch.zeros_like(total))


def build_gpu_brick_atlas(need: set[tuple[int, int, int]], brick_cache: dict, device: str = "cuda", grid_shape=(160, 72, 72)):
    """Pack all non-empty 128^3 uint8 bricks of `need` into a sparse GPU atlas + int32 LUT."""
    gz, gy, gx = grid_shape
    present = [c for c in sorted(need) if brick_cache.get(c) is not None]
    atlas_cpu = np.zeros((len(present) + 1, 128, 128, 128), dtype=np.uint8)
    lut_cpu = np.zeros((gz, gy, gx), dtype=np.int32)
    for idx, c in enumerate(present, start=1):
        zc, yc, xc = c
        if 0 <= zc < gz and 0 <= yc < gy and 0 <= xc < gx:
            atlas_cpu[idx] = brick_cache[c]
            lut_cpu[zc, yc, xc] = idx
    return torch.from_numpy(atlas_cpu).to(device), torch.from_numpy(lut_cpu).to(device)


@torch.inference_mode()
def sample_from_atlas_gpu(xg, yg, zg, nxg, nyg, nzg, vg, atlas_gpu: torch.Tensor, lut_gpu: torch.Tensor,
                          level_scale: float = 2.0, layers: int = 17, out_step_vox: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 8-corner trilinear sampling directly from the sparse uint8 GPU brick atlas."""
    device = atlas_gpu.device
    gz, gy, gx = lut_gpu.shape
    gh, gw = xg.shape
    px_per_cell = int(round(HX_STRIDE / out_step_vox))
    H, W = (gh - 1) * px_per_cell + 1, (gw - 1) * px_per_cell + 1

    t_grid = torch.from_numpy(np.stack([xg, yg, zg, nxg, nyg, nzg, vg.astype(np.float32)], axis=0))[None].to(device=device, dtype=torch.float32)
    up = F.interpolate(t_grid, size=(H, W), mode="bilinear", align_corners=True)[0]
    xu, yu, zu, nxu, nyu, nzu, vu_f = up[0], up[1], up[2], up[3], up[4], up[5], up[6]
    vu = vu_f > 0.999
    if not bool(vu.any()):
        return torch.zeros((layers, H, W), device=device, dtype=torch.float32), vu
    nn = torch.clamp(torch.sqrt(nxu * nxu + nyu * nyu + nzu * nzu), min=1e-6)
    nxu, nyu, nzu = nxu / nn, nyu / nn, nzu / nn

    offs = torch.arange(-8, 9, device=device, dtype=torch.float32) if layers == 17 else (
        torch.arange(layers, device=device, dtype=torch.float32) - (layers - 1) / 2.0
    )
    xv, yv, zv = xu[vu] / level_scale, yu[vu] / level_scale, zu[vu] / level_scale
    nvx, nvy, nvz = nxu[vu] / level_scale, nyu[vu] / level_scale, nzu[vu] / level_scale

    stack = torch.zeros((layers, H, W), device=device, dtype=torch.float32)
    for li in range(layers):
        off = offs[li]
        px = torch.clamp(xv + off * nvx, 0.0, gx * 128 - 2.001)
        py = torch.clamp(yv + off * nvy, 0.0, gy * 128 - 2.001)
        pz = torch.clamp(zv + off * nvz, 0.0, gz * 128 - 2.001)
        x0, y0, z0 = px.floor().long(), py.floor().long(), pz.floor().long()
        fx, fy, fz = px - x0.float(), py - y0.float(), pz - z0.float()
        acc = torch.zeros_like(fx)
        for dz in (0, 1):
            wz = fz if dz else (1.0 - fz)
            zz = z0 + dz
            zc_i, zo_i = zz >> 7, zz & 127
            for dy in (0, 1):
                wy = wz * (fy if dy else (1.0 - fy))
                yy = y0 + dy
                yc_i, yo_i = yy >> 7, yy & 127
                for dx in (0, 1):
                    w = wy * (fx if dx else (1.0 - fx))
                    xx = x0 + dx
                    slot = lut_gpu[zc_i, yc_i, xx >> 7]
                    acc = acc + w * atlas_gpu[slot, zo_i, yo_i, xx & 127].float()
        stack[li, vu] = acc
    return stack, vu


def needed_bricks_for_strip(X, Y, Z, V, r0: int, r1: int, level_scale: float, margin_vox_l0: float = 10.0) -> set[tuple[int, int, int]]:
    sub_v = V[r0:r1]
    if not sub_v.any():
        return set()
    xs = X[r0:r1][sub_v] / level_scale
    ys = Y[r0:r1][sub_v] / level_scale
    zs = Z[r0:r1][sub_v] / level_scale
    m = margin_vox_l0 / level_scale
    need = set()
    for sz in (-m, m):
        zc = np.clip(np.floor((zs + sz) / 128.0).astype(np.int64), 0, 200)
        for sy in (-m, m):
            yc = np.clip(np.floor((ys + sy) / 128.0).astype(np.int64), 0, 100)
            for sx in (-m, m):
                xc = np.clip(np.floor((xs + sx) / 128.0).astype(np.int64), 0, 100)
                for code in np.unique((zc * 10000) + (yc * 100) + xc).tolist():
                    need.add((code // 10000, (code // 100) % 100, code % 100))
    return need


def fetch_bricks(http: urllib3.PoolManager, vol_base: str, need: set[tuple[int, int, int]], cache: dict, workers: int = 64) -> int:
    todo = [c for c in sorted(need) if c not in cache]
    if not todo:
        return 0

    def get_one(c):
        url = f"{vol_base}/{c[0]}/{c[1]}/{c[2]}"
        for attempt in range(3):
            try:
                r = http.request("GET", url, timeout=30.0)
                if r.status == 200 and len(r.data) == 128 ** 3:
                    return c, np.frombuffer(r.data, dtype=np.uint8).reshape(128, 128, 128)
                if r.status == 404:
                    return c, None
            except Exception:
                if attempt == 2:
                    return c, None
                time.sleep(0.5 * (attempt + 1))
        return c, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for c, arr in pool.map(get_one, todo):
            cache[c] = arr
    return len(todo)


def merge_top_candidates(cands: list[dict], new_hit: dict, max_keep: int = 60, min_dist_nodes: float = 10.0) -> list[dict]:
    """Keep top non-overlapping candidates by amplitude-calibrated score."""
    for existing in cands:
        if existing["mir"] == new_hit["mir"] and existing["rot"] == new_hit["rot"]:
            if math.hypot(existing["r_node"] - new_hit["r_node"], existing["c_node"] - new_hit["c_node"]) < min_dist_nodes:
                if new_hit["score"] > existing["score"]:
                    existing.update(new_hit)
                cands.sort(key=lambda d: -d["score"])
                return cands[:max_keep]
    cands.append(new_hit)
    cands.sort(key=lambda d: -d["score"])
    return cands[:max_keep]


def screen_sheet(items: list[dict], sheet_dir: Path, state_json: Path, row_ranges: list[tuple[int, int]]) -> dict[int, list[dict]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_ld = time.time()
    X = tifffile.imread(str(sheet_dir / "x.tif"))
    Y = tifffile.imread(str(sheet_dir / "y.tif"))
    Z = tifffile.imread(str(sheet_dir / "z.tif"))
    NX = tifffile.imread(str(sheet_dir / "nx.tif"))
    NY = tifffile.imread(str(sheet_dir / "ny.tif"))
    NZ = tifffile.imread(str(sheet_dir / "nz.tif"))
    V = (X > 0) & (Y > 0) & (Z > 0)
    GH, GW = V.shape
    print(f"[screen] loaded {sheet_dir.parent.name} ({GH}x{GW}, valid={V.mean():.3f}) into RAM in {time.time()-t_ld:.1f}s", flush=True)

    candidates: dict[int, list[dict]] = {it["idx"]: [] for it in items}
    done_strips: set[int] = set()
    if state_json.is_file():
        saved = json.loads(state_json.read_text())
        done_strips = set(saved.get("done_strips", []))
        for k, v in saved.get("candidates", {}).items():
            candidates[int(k)] = v
        print(f"[screen] resumed {len(done_strips)} finished strips from {state_json}", flush=True)

    torch.backends.cudnn.benchmark = False
    model, v_infer = load_reader_v3("cuda")
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    brick_cache: dict[tuple[int, int, int], np.ndarray | None] = {}

    strip_rows = 64
    strip_step = 54
    col_win = 256
    col_step = 252

    strips = []
    for r_start, r_end in row_ranges:
        for r0 in range(r_start, min(r_end, GH - 16), strip_step):
            if r0 not in strips:
                strips.append(r0)

    for si, r0 in enumerate(strips):
        r1 = min(GH, r0 + strip_rows + 1)
        if r0 in done_strips:
            continue
        active_items = items
        t0 = time.time()
        need = needed_bricks_for_strip(X, Y, Z, V, r0, r1, level_scale=2.0)
        if len(brick_cache) + len(need - set(brick_cache)) > 4500:
            keep = need
            brick_cache = {k: v for k, v in brick_cache.items() if k in keep}
        fetched = fetch_bricks(http, VOL_BASE_L1, need, brick_cache, workers=64)
        t_fetch = time.time() - t0
        print(f"  [strip {si+1}/{len(strips)} rows {r0}..{r1}] fetched {fetched}/{len(need)} bricks in {t_fetch:.1f}s", flush=True)

        t_gpu0 = time.time()
        atlas_gpu, lut_gpu = build_gpu_brick_atlas(need, brick_cache, device="cuda")

        h_strip4 = ((r1 - r0 - 1) * HX_STRIDE) // 4 + 1
        w_strip4 = ((GW - 1) * HX_STRIDE) // 4 + 1
        strip_ref4 = np.zeros((h_strip4, w_strip4), dtype=np.float32)
        strip_val4 = np.zeros((h_strip4, w_strip4), dtype=np.float32)
        n_wins = 0
        pending_tiles = []
        pending_meta = []

        def flush_pending():
            if not pending_tiles:
                return
            batch = torch.stack(pending_tiles, dim=0)
            vbatch = torch.stack(pending_v, dim=0).float()[:, None]
            normed = gpu_normalize_robust(batch).unsqueeze(1)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                probs_t, _ = v_infer.logits_to_probabilities(model(normed), image_hw=(512, 512), logged_resize=True)
            probs = probs_t[:, 0].float()
            p4_all = F.avg_pool2d(probs[:, None], 4)[:, 0].cpu().numpy()
            v4_all = (F.avg_pool2d(vbatch, 4)[:, 0] > 0.90).cpu().numpy().astype(np.float32)
            for (x4_start, yi_m), p4_np, v4_np in zip(pending_meta, p4_all, v4_all):
                y4_start = yi_m * 128
                trim_l = 4 if x4_start > 0 else 0
                sh = min(128, h_strip4 - y4_start)
                sw = min(128 - trim_l, w_strip4 - (x4_start + trim_l))
                if sh > 0 and sw > 0:
                    strip_ref4[y4_start:y4_start + sh, x4_start + trim_l:x4_start + trim_l + sw] = p4_np[:sh, trim_l:trim_l + sw]
                    strip_val4[y4_start:y4_start + sh, x4_start + trim_l:x4_start + trim_l + sw] = v4_np[:sh, trim_l:trim_l + sw]
            pending_tiles.clear()
            pending_v.clear()
            pending_meta.clear()

        pending_v = []
        for c0 in range(0, GW - 8, col_step):
            c1 = min(GW, c0 + col_win + 1)
            vg = V[r0:r1, c0:c1]
            if vg.mean() < 0.04:
                continue
            n_wins += 1
            xg, yg, zg = np.asarray(X[r0:r1, c0:c1]), np.asarray(Y[r0:r1, c0:c1]), np.asarray(Z[r0:r1, c0:c1])
            # CRITICAL: negate stored (nx,ny,nz) so normal matches recto writing direction & prizesheet257 compute_normals!
            nxg = -np.asarray(NX[r0:r1, c0:c1])
            nyg = -np.asarray(NY[r0:r1, c0:c1])
            nzg = -np.asarray(NZ[r0:r1, c0:c1])
            stack_gpu, vu_gpu = sample_from_atlas_gpu(xg, yg, zg, nxg, nyg, nzg, vg, atlas_gpu, lut_gpu, level_scale=2.0, layers=17, out_step_vox=1.0)
            W_sub = stack_gpu.shape[2]
            for xi in range(0, max(1, W_sub - 64), 480):
                xi_n = xi // 16
                x4_tile = c0 * 4 + (xi // 4)
                for yi in (0, 1):
                    yi_n = yi * 32
                    if vg[yi_n:yi_n + 33, xi_n:xi_n + 33].mean() < 0.12:
                        continue
                    y_s = yi * 512
                    sub_s = stack_gpu[:, y_s:y_s + 512, xi:xi + 512]
                    sub_v = vu_gpu[y_s:y_s + 512, xi:xi + 512]
                    if sub_s.shape[1] < 512 or sub_s.shape[2] < 512:
                        pad_s = torch.zeros((17, 512, 512), device=stack_gpu.device, dtype=torch.float32)
                        pad_v = torch.zeros((512, 512), device=stack_gpu.device, dtype=torch.bool)
                        pad_s[:, :sub_s.shape[1], :sub_s.shape[2]] = sub_s
                        pad_v[:sub_v.shape[0], :sub_v.shape[1]] = sub_v
                        sub_s, sub_v = pad_s, pad_v
                    pending_tiles.append(sub_s)
                    pending_v.append(sub_v)
                    pending_meta.append((x4_tile, yi))
                    if len(pending_tiles) >= 16:
                        flush_pending()
            del stack_gpu, vu_gpu
        flush_pending()
        del atlas_gpu, lut_gpu
        torch.cuda.empty_cache()
        t_gpu = time.time() - t_gpu0
        strips_dir = OUT_DIR / f"strips_{sheet_dir.parent.name}"
        strips_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(
            strips_dir / f"strip_r{r0:04d}_{r1:04d}_4x.tif",
            np.where(strip_val4 > 0.5, np.rint(np.clip(strip_ref4, 0, 1) * 255).astype(np.uint8), 0),
            compression="zlib",
        )
        print(f"  [strip {si+1}/{len(strips)}] gpu reader-v3 on {n_wins} windows in {t_gpu:.1f}s (p99={np.quantile(strip_ref4[strip_val4>0.5], 0.99) if (strip_val4>0.5).any() else 0:.3f})", flush=True)

        # Ultra-fast GPU F.conv2d normalized cross-correlation + 2D GPU NMS across the entire strip (~0.4s vs 150s CPU!)
        t_m0 = time.time()
        h8, w8 = h_strip4 // 2, w_strip4 // 2
        strip_ref8 = cv2.resize(strip_ref4[:h8 * 2, :w8 * 2], (w8, h8), interpolation=cv2.INTER_AREA)
        strip_val8 = (cv2.resize(strip_val4[:h8 * 2, :w8 * 2], (w8, h8), interpolation=cv2.INTER_AREA) > 0.90).astype(np.float32)

        with torch.inference_mode():
            ref8_t = torch.from_numpy(strip_ref8)[None, None].cuda()
            ref8_sq_t = ref8_t * ref8_t
            val8_t = torch.from_numpy(strip_val8)[None, None].cuda()
            bmax8_t = F.max_pool2d(ref8_t, kernel_size=15, stride=1, padding=7)

            for it in active_items:
                idx = it["idx"]
                for (mir, rot), (tpl4, tpl_vfrac, rot_variants) in it["syms4"].items():
                    th8, tw8 = max(6, tpl4.shape[0] // 2), max(6, tpl4.shape[1] // 2)
                    th4, tw4 = tpl4.shape
                    if th8 >= h8 or tw8 >= w8:
                        continue
                    tpl8 = cv2.resize(tpl4, (tw8, th8), interpolation=cv2.INTER_AREA)
                    tz = tpl8 - float(tpl8.mean())
                    tnorm = float(np.linalg.norm(tz))
                    if tnorm < 1e-5:
                        continue
                    wk = torch.from_numpy((tz / tnorm).astype(np.float32))[None, None].cuda()
                    min_v = max(0.82, tpl_vfrac - 0.12)

                    vcov = F.avg_pool2d(val8_t, (th8, tw8), stride=1)
                    mean_r = F.avg_pool2d(ref8_t, (th8, tw8), stride=1)
                    sq_r = F.avg_pool2d(ref8_sq_t, (th8, tw8), stride=1)
                    denom = torch.sqrt(torch.clamp((sq_r - mean_r * mean_r) * (th8 * tw8), min=1e-7))
                    cc8_t = F.conv2d(ref8_t, wk) / denom
                    oh8, ow8 = cc8_t.shape[2], cc8_t.shape[3]
                    cy_o, cx_o = th8 // 2, tw8 // 2
                    amp_ok = bmax8_t[:, :, cy_o:cy_o + oh8, cx_o:cx_o + ow8] >= 0.48
                    cc8_t = torch.where((vcov >= min_v) & amp_ok, cc8_t, torch.full_like(cc8_t, -1.0))

                    # 2D NMS (radius 12 px at 8x = 0.9 mm) directly on GPU + top-24 peaks across strip
                    nms_max = F.max_pool2d(cc8_t, kernel_size=25, stride=1, padding=12)
                    peaks_mask = (cc8_t >= 0.48) & (cc8_t >= nms_max - 1e-6)
                    p_idx = torch.nonzero(peaks_mask[0, 0], as_tuple=False)
                    if p_idx.numel() == 0:
                        continue
                    p_vals = cc8_t[0, 0, p_idx[:, 0], p_idx[:, 1]]
                    if p_vals.numel() > 28:
                        top_k = torch.topk(p_vals, 28).indices
                        p_idx = p_idx[top_k]
                    peaks_yx = p_idx.cpu().numpy()

                    for ly, lx in peaks_yx:
                        y4_c, x4_c = int(ly) * 2, int(lx) * 2
                        ry0 = max(0, y4_c - 16)
                        ry1 = min(h_strip4, y4_c + th4 + 16)
                        rx0 = max(0, x4_c - 16)
                        rx1 = min(w_strip4, x4_c + tw4 + 16)
                        if ry1 - ry0 <= th4 or rx1 - rx0 <= tw4:
                            continue
                        sub_r4 = strip_ref4[ry0:ry1, rx0:rx1]
                        sub_v4 = strip_val4[ry0:ry1, rx0:rx1]
                        ok4 = cv2.boxFilter(sub_v4, -1, (tw4, th4), anchor=(0, 0), normalize=True)[:ry1 - ry0 - th4 + 1, :rx1 - rx0 - tw4 + 1] >= min_v
                        if not ok4.any():
                            continue
                        best_comb = -1.0
                        best_hit = None
                        for da, td4, vd4 in rot_variants:
                            cc4 = cv2.matchTemplate(sub_r4, td4, cv2.TM_CCOEFF_NORMED)
                            cc4[~ok4] = -1.0
                            _, mx4, _, loc4 = cv2.minMaxLoc(cc4)
                            if mx4 < 0.50:
                                continue
                            patch4 = sub_r4[loc4[1]:loc4[1] + th4, loc4[0]:loc4[0] + tw4]
                            if float(patch4.max()) < 0.52:
                                continue
                            mae4 = float(np.abs(patch4[vd4] - td4[vd4]).mean()) if vd4.any() else float(np.abs(patch4 - td4).mean())
                            comb = 0.75 * float(mx4) + 0.25 * max(0.0, 1.0 - 4.0 * mae4)
                            if comb > best_comb:
                                best_comb = comb
                                cy4 = ry0 + loc4[1] + th4 * 0.5
                                cx4 = rx0 + loc4[0] + tw4 * 0.5
                                best_hit = {
                                    "score": round(comb, 4),
                                    "ncc4": round(float(mx4), 4),
                                    "mae4": round(mae4, 4),
                                    "r_node": round(r0 + cy4 / 4.0, 2),
                                    "c_node": round(cx4 / 4.0, 2),
                                    "mir": mir,
                                    "rot": rot,
                                    "da": da,
                                }
                        if best_hit is not None and best_hit["score"] >= 0.55:
                            candidates[idx] = merge_top_candidates(candidates[idx], best_hit)
            del ref8_t, ref8_sq_t, val8_t, bmax8_t
            torch.cuda.empty_cache()
        t_match = time.time() - t_m0

        done_strips.add(r0)
        state_json.write_text(json.dumps({
            "done_strips": sorted(done_strips),
            "candidates": {str(k): v for k, v in candidates.items()},
        }, indent=1))
        top_scores = sorted([c[0]["score"] if c else 0.0 for c in candidates.values()], reverse=True)
        print(f"[screen {si+1}/{len(strips)}] rows {r0}..{r1}: need={len(need)} fetched={fetched} ({t_fetch:.1f}s), "
              f"wins={n_wins} gpu={t_gpu:.1f}s match={t_match:.1f}s total={time.time()-t0:.1f}s | "
              f"best5={top_scores[:5]} median={np.median(top_scores):.3f}", flush=True)
    return candidates


def rank_segment_candidates(items: list[dict], candidates: dict[int, list[dict]]) -> dict[str, list[dict]]:
    """Group items by segment_id and rank candidate placements using multi-letter constellation consistency."""
    by_seg: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_seg[it["segment_id"]].append(it)

    ranked_by_seg: dict[str, list[dict]] = {}
    for seg_id, seg_items in sorted(by_seg.items()):
        proposals = []
        for anchor in seg_items:
            for cand in candidates.get(anchor["idx"], []):
                mir, rot = cand["mir"], cand["rot"]
                da = float(cand.get("da", 0.0))
                r_a, c_a = cand["r_node"], cand["c_node"]
                member_scores = []
                member_locs = {}
                for other in seg_items:
                    if other["idx"] == anchor["idx"]:
                        member_scores.append(cand["score"])
                        member_locs[other["idx"]] = (r_a, c_a)
                        continue
                    dx_mm = other["cx_mm"] - anchor["cx_mm"]
                    dy_mm = other["cy_mm"] - anchor["cy_mm"]
                    dr_mm, dc_mm = vec_sym_angle_mm(dx_mm, dy_mm, mir, rot, da)
                    pred_r = r_a + dr_mm / NODE_MM
                    pred_c = c_a + dc_mm / NODE_MM
                    best_other = 0.0
                    best_rc = (pred_r, pred_c)
                    for oc in candidates.get(other["idx"], []):
                        if oc["mir"] == mir and oc["rot"] == rot:
                            dist = math.hypot(oc["r_node"] - pred_r, oc["c_node"] - pred_c)
                            if dist <= 32.0 and oc["score"] > best_other:
                                best_other = oc["score"]
                                best_rc = (oc["r_node"], oc["c_node"])
                    member_scores.append(best_other)
                    member_locs[other["idx"]] = best_rc
                n_matched = sum(s > 0.55 for s in member_scores)
                combo_score = sum(member_scores) + 0.65 * (n_matched - 1)
                proposals.append({
                    "combo_score": round(combo_score, 4),
                    "mean_score": round(float(np.mean(member_scores)), 4),
                    "n_matched": n_matched,
                    "n_total": len(seg_items),
                    "mir": mir,
                    "rot": rot,
                    "da": da,
                    "anchor_idx": anchor["idx"],
                    "member_locs": {str(k): [round(v[0], 2), round(v[1], 2)] for k, v in member_locs.items()},
                })
        proposals.sort(key=lambda p: -p["combo_score"])
        dedup = []
        for p in proposals:
            a_key = str(seg_items[0]["idx"])
            pr, pc = p["member_locs"][a_key]
            if any(q["mir"] == p["mir"] and q["rot"] == p["rot"] and
                   math.hypot(q["member_locs"][a_key][0] - pr, q["member_locs"][a_key][1] - pc) < 14.0 for q in dedup):
                continue
            dedup.append(p)
            if len(dedup) >= 8:
                break
        ranked_by_seg[seg_id] = dedup
    return ranked_by_seg


def clean_previous_257_renders(zarr_dir: Path) -> None:
    import shutil
    for pat_dir, pat in [
        (zarr_dir, "ph257_hx_*.zarr"),
        (zarr_dir, "2026120201*.zarr"),
        (REPO / "dilated_inklabels", "2026120201*.png"),
        (REPO / "train_masks", "2026120201*.png"),
        (REPO / "holdout_exclusion_257", "2026120201*.png"),
        (REPO / "surface_labels", "2026120201*"),
        (REPO / "masks", "ph257_hx_*.png"),
        (REPO / "masks", "2026120201*.png"),
        (REPO / "masks" / "extras", "ph257_hx_*.png"),
    ]:
        if not pat_dir.exists():
            continue
        for p in pat_dir.glob(pat):
            if p.is_symlink() or p.is_file():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)


def verify_and_build(items: list[dict], ranked_by_seg: dict[str, list[dict]], sheet_dir: Path, min_ncc: float = 0.85) -> None:
    """Verify top candidates on exact Level-0 CT (9.362 um), align depth & small angle, render 28-layer zarrs + 18vx exclusions."""
    sys.path.insert(0, str(REPO))
    import assemble_test_segments as test_asm
    from utils import mix6

    clean_previous_257_renders(mix6.zarr_dir())

    X = tifffile.imread(str(sheet_dir / "x.tif"))
    Y = tifffile.imread(str(sheet_dir / "y.tif"))
    Z = tifffile.imread(str(sheet_dir / "z.tif"))
    NX = tifffile.imread(str(sheet_dir / "nx.tif"))
    NY = tifffile.imread(str(sheet_dir / "ny.tif"))
    NZ = tifffile.imread(str(sheet_dir / "nz.tif"))
    V = (X > 0) & (Y > 0) & (Z > 0)
    GH, GW = V.shape

    ps_dir = REPO / "tifxyz" / "prizesheet257_12_1"
    px, py, pz = [tifffile.imread(str(ps_dir / f"{k}.tif")).astype(np.float64) for k in "xyz"]
    pv = (px > 0) & (py > 0) & (pz > 0)
    gh_p, gw_p = px.shape
    hp, wp = (gh_p - 1) * 8 + 1, (gw_p - 1) * 8 + 1
    px_d = cv2.resize(px, (wp, hp), interpolation=cv2.INTER_LINEAR)
    py_d = cv2.resize(py, (wp, hp), interpolation=cv2.INTER_LINEAR)
    pz_d = cv2.resize(pz, (wp, hp), interpolation=cv2.INTER_LINEAR)
    pv_d = cv2.resize(pv.astype(np.float32), (wp, hp), interpolation=cv2.INTER_LINEAR) > 0.99
    ps_tree = cKDTree(np.stack([px_d[pv_d], py_d[pv_d], pz_d[pv_d]], axis=-1))

    model, v_infer = load_reader_v3("cuda")
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    l0_cache: dict[tuple[int, int, int], np.ndarray | None] = {}

    by_seg: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_seg[it["segment_id"]].append(it)

    verified = []
    montage_rows = []
    sheet_idx = 0

    for seg_id, proposals in sorted(ranked_by_seg.items()):
        seg_items = [it for it in by_seg[seg_id] if it["mask"] is not None]
        if not seg_items or not proposals:
            print(f"[verify] SKIP {seg_id}: no masked items or no candidates", flush=True)
            continue

        best_ver = None
        for pi, prop in enumerate(proposals[:8]):
            mir, rot = prop["mir"], prop["rot"]
            locs = {int(k): v for k, v in prop["member_locs"].items() if int(k) in {it["idx"] for it in seg_items}}
            rs = [v[0] for v in locs.values()]
            cs = [v[1] for v in locs.values()]
            r0 = max(0, int(math.floor(min(rs))) - 26)
            r1 = min(GH, int(math.ceil(max(rs))) + 27)
            c0 = max(0, int(math.floor(min(cs))) - 26)
            c1 = min(GW, int(math.ceil(max(cs))) + 27)
            if r1 - r0 < 16 or c1 - c0 < 16:
                continue

            vg = V[r0:r1, c0:c1]
            if vg.mean() < 0.05:
                continue
            xg_base, yg_base, zg_base = np.asarray(X[r0:r1, c0:c1]), np.asarray(Y[r0:r1, c0:c1]), np.asarray(Z[r0:r1, c0:c1])
            # Negate stored (nx,ny,nz) so normal points in recto writing direction matching prizesheet257
            nxg = -np.asarray(NX[r0:r1, c0:c1])
            nyg = -np.asarray(NY[r0:r1, c0:c1])
            nzg = -np.asarray(NZ[r0:r1, c0:c1])

            sub_pts = np.stack([xg_base[vg], yg_base[vg], zg_base[vg]], axis=-1)
            need = set()
            for sz in (-18.0, 0.0, 18.0):
                zc = np.clip(np.floor((sub_pts[:, 2] + sz) / 128.0).astype(np.int64), 0, 200)
                for sy in (-18.0, 0.0, 18.0):
                    yc = np.clip(np.floor((sub_pts[:, 1] + sy) / 128.0).astype(np.int64), 0, 100)
                    for sx in (-18.0, 0.0, 18.0):
                        xc = np.clip(np.floor((sub_pts[:, 0] + sx) / 128.0).astype(np.int64), 0, 100)
                        for code in np.unique(zc * 10000 + yc * 100 + xc).tolist():
                            need.add((code // 10000, (code // 100) % 100, code % 100))
            if len(l0_cache) > 2500:
                l0_cache.clear()
            fetch_bricks(http, VOL_BASE_L0, need, l0_cache, workers=64)
            atlas_l0, lut_l0 = build_gpu_brick_atlas(need, l0_cache, device="cuda", grid_shape=(160, 72, 72))

            for d_shift in (0.0, -3.5, 3.5, -6.0, 6.0):
                xg = xg_base + d_shift * nxg
                yg = yg_base + d_shift * nyg
                zg = zg_base + d_shift * nzg
                stack17, vu = sample_from_atlas_gpu(xg, yg, zg, nxg, nyg, nzg, vg, atlas_l0, lut_l0, level_scale=1.0, layers=17, out_step_vox=1.0)
                prob0 = run_reader_gpu(model, v_infer, stack17, patch=384, stride=192, batch_size=12).cpu().numpy()
                vu_np = vu.cpu().numpy().astype(np.float32)
                del stack17, vu

                matched_items = []
                for it in seg_items:
                    scale_1x = it["um_per_px"] / VOX_UM
                    ink_sym = apply_sym(it["ink"], mir, rot)
                    val_sym = apply_sym(it["valid"].astype(np.float32), mir, rot)
                    msk_sym = apply_sym(it["mask"].astype(np.uint8) * 255, mir, rot)
                    th = int(round(ink_sym.shape[0] * scale_1x))
                    tw = int(round(ink_sym.shape[1] * scale_1x))
                    tpl1_0 = cv2.resize(ink_sym, (tw, th), interpolation=cv2.INTER_CUBIC)
                    val1_0 = cv2.resize(val_sym, (tw, th), interpolation=cv2.INTER_LINEAR)
                    msk1_0 = cv2.resize(msk_sym, (tw, th), interpolation=cv2.INTER_NEAREST)
                    fill_v = float(tpl1_0[val1_0 > 0.5].mean()) if (val1_0 > 0.5).any() else 0.30
                    if th >= prob0.shape[0] or tw >= prob0.shape[1]:
                        continue
                    ok_cov = cv2.boxFilter(vu_np, -1, (tw, th), anchor=(0, 0), normalize=True)[:prob0.shape[0] - th + 1, :prob0.shape[1] - tw + 1]
                    ok = ok_cov >= max(0.82, float((val1_0 > 0.5).mean()) - 0.12)
                    pred_r, pred_c = locs[it["idx"]]
                    py_c = (pred_r - r0) * HX_STRIDE - th * 0.5
                    px_c = (pred_c - c0) * HX_STRIDE - tw * 0.5
                    yy, xx = np.ogrid[:ok.shape[0], :ok.shape[1]]
                    near_box = (np.abs(yy - py_c) <= 260) & (np.abs(xx - px_c) <= 260)
                    ok_search = ok & near_box
                    if not ok_search.any():
                        ok_search = ok
                    if not ok_search.any():
                        continue

                    best_m = None
                    for da in (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0):
                        tpl1 = rotate_keep_center(tpl1_0, da, cv2.INTER_LINEAR, fill_v)
                        val1 = rotate_keep_center(val1_0, da, cv2.INTER_LINEAR, 0.0) > 0.5
                        msk1 = rotate_keep_center(msk1_0, da, cv2.INTER_NEAREST, 0.0) > 127
                        cc = cv2.matchTemplate(prob0, tpl1, cv2.TM_CCOEFF_NORMED)
                        cc[~ok_search] = -1.0
                        _, mx, _, loc = cv2.minMaxLoc(cc)
                        if mx < 0.50:
                            continue
                        patch = prob0[loc[1]:loc[1] + th, loc[0]:loc[0] + tw]
                        pmax = float(patch.max())
                        mae = float(np.abs(patch[val1] - tpl1[val1]).mean()) if val1.any() else float(np.abs(patch - tpl1).mean())
                        comb = float(mx) - 1.2 * mae
                        if best_m is None or comb > best_m["comb"]:
                            best_m = {
                                "item": it,
                                "comb": comb,
                                "ncc_l0": float(mx),
                                "mae_l0": mae,
                                "pmax_l0": pmax,
                                "da": da,
                                "y0": int(loc[1]),
                                "x0": int(loc[0]),
                                "th": th,
                                "tw": tw,
                                "tpl1": tpl1,
                                "val1": val1,
                                "msk1": msk1,
                            }
                    if best_m is not None:
                        matched_items.append(best_m)

                if not matched_items:
                    continue
                mean_comb = float(np.mean([m["comb"] for m in matched_items]))
                mean_ncc = float(np.mean([m["ncc_l0"] for m in matched_items]))
                max_ncc = float(np.max([m["ncc_l0"] for m in matched_items]))
                if best_ver is None or mean_comb > best_ver["mean_comb"]:
                    best_ver = {
                        "mean_comb": mean_comb,
                        "mean_ncc": mean_ncc,
                        "max_ncc": max_ncc,
                        "mir": mir,
                        "rot": rot,
                        "d_shift": d_shift,
                        "r0": r0, "r1": r1, "c0": c0, "c1": c1,
                        "need": need,
                        "xg": xg, "yg": yg, "zg": zg, "nxg": nxg, "nyg": nyg, "nzg": nzg, "vg": vg,
                        "prob0": prob0,
                        "matched_items": matched_items,
                    }
            del atlas_l0, lut_l0
            if best_ver is not None and best_ver["mean_ncc"] >= 0.90 and all(m["mae_l0"] <= 0.09 for m in best_ver["matched_items"]):
                break

        if best_ver is None:
            print(f"[verify] FAIL {seg_id}: no valid L0 evaluation", flush=True)
            continue

        # Strict physical true-match filter: high NCC + low raw MAE + strong ink amplitude!
        has_strong_sibling = any(
            (m["ncc_l0"] >= 0.85 and m["mae_l0"] <= 0.11 and m["pmax_l0"] >= 0.62)
            or (m["ncc_l0"] >= 0.78 and m["mae_l0"] <= 0.080 and m["pmax_l0"] >= 0.62)
            for m in best_ver["matched_items"]
        )
        kept_items = []
        for m in best_ver["matched_items"]:
            is_rv3 = m["item"]["model"] == "reader-v3"
            if m["pmax_l0"] < 0.60:
                continue
            if m["ncc_l0"] >= 0.78 and m["mae_l0"] <= 0.085:
                kept_items.append(m)
            elif is_rv3 and m["ncc_l0"] >= min_ncc and m["mae_l0"] <= 0.115:
                kept_items.append(m)
            elif (not is_rv3) and m["ncc_l0"] >= (min_ncc - 0.03) and m["mae_l0"] <= 0.14:
                kept_items.append(m)
            elif has_strong_sibling and m["ncc_l0"] >= 0.75 and m["mae_l0"] <= 0.135:
                kept_items.append(m)

        min_mae = min(m["mae_l0"] for m in best_ver["matched_items"])
        print(f"[verify] {seg_id}: L0 mean_ncc={best_ver['mean_ncc']:.4f} max_ncc={best_ver['max_ncc']:.4f} "
              f"min_mae={min_mae:.4f} d={best_ver['d_shift']:+.0f} mir={best_ver['mir']} rot={best_ver['rot']*90} "
              f"kept={len(kept_items)}/{len(seg_items)}", flush=True)
        if not kept_items:
            continue

        # Render full 28-layer uint8 zarr (layers -13.5..+13.5 along hx5 normal towards umbilicus)
        sheet_idx += 1
        alias = ALIAS_BASE + sheet_idx
        render_name = f"ph257_hx_{sheet_idx:03d}"
        fetch_bricks(http, VOL_BASE_L0, best_ver["need"], l0_cache, workers=64)
        atlas_l0, lut_l0 = build_gpu_brick_atlas(best_ver["need"], l0_cache, device="cuda", grid_shape=(160, 72, 72))
        stack28, vu28 = sample_from_atlas_gpu(
            best_ver["xg"], best_ver["yg"], best_ver["zg"],
            best_ver["nxg"], best_ver["nyg"], best_ver["nzg"], best_ver["vg"],
            atlas_l0, lut_l0, level_scale=1.0, layers=28, out_step_vox=1.0,
        )
        vol28 = torch.clamp(torch.round(stack28), 0, 255).to(torch.uint8).cpu().numpy()
        mask_u8 = (vol28[14] > 0).astype(np.uint8) * 255
        H, W = mask_u8.shape
        del stack28, vu28, atlas_l0, lut_l0

        # Exact 3D distance of every pixel to prizesheet257_12_1 (corner-aligned interpolation matching sample_chunk_gpu)
        t_xyz = torch.from_numpy(np.stack([best_ver["xg"], best_ver["yg"], best_ver["zg"]], axis=0))[None].float()
        up_xyz = F.interpolate(t_xyz, size=(H, W), mode="bilinear", align_corners=True)[0].numpy()
        xu, yu, zu = up_xyz[0], up_xyz[1], up_xyz[2]
        valid_px = mask_u8 > 0
        pts = np.stack([xu[valid_px], yu[valid_px], zu[valid_px]], axis=-1)
        dists, _ = ps_tree.query(pts, distance_upper_bound=50.0, workers=-1)
        excl_mask = np.zeros((H, W), dtype=bool)
        excl_mask[valid_px] = dists <= (EXCLUSION_RADIUS_VOX + 1.25)
        # 5 px safety dilation just like holdout_exclusion.zone
        if excl_mask.any():
            excl_mask = cv2.dilate(excl_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        # Build dilated_inklabels and train_masks (supervising ONLY verified crop boxes outside exclusion!)
        ink_label = np.zeros((H, W), dtype=np.uint8)
        train_mask = np.zeros((H, W), dtype=np.uint8)
        for m in kept_items:
            y0, x0, th, tw = m["y0"], m["x0"], m["th"], m["tw"]
            ink_label[y0:y0 + th, x0:x0 + tw][m["msk1"]] = 255
            train_mask[y0:y0 + th, x0:x0 + tw][m["val1"]] = 255

            # Diagnostic visual tile
            p_crop = np.clip(best_ver["prob0"][y0:y0 + th, x0:x0 + tw], 0, 1)
            t_crop = np.clip(m["tpl1"], 0, 1)
            vis_h = 160
            vis_w = max(80, int(round(tw * vis_h / max(th, 1))))
            c1_rgb = np.repeat((cv2.resize(t_crop, (vis_w, vis_h)) * 255).astype(np.uint8)[..., None], 3, axis=-1)
            c2_rgb = np.repeat((cv2.resize(p_crop, (vis_w, vis_h)) * 255).astype(np.uint8)[..., None], 3, axis=-1)
            ov = c2_rgb.copy()
            mr = cv2.resize(m["msk1"].astype(np.uint8), (vis_w, vis_h), interpolation=cv2.INTER_NEAREST) > 0
            ov[mr] = (0.45 * ov[mr] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
            excl_sub = cv2.resize(excl_mask[y0:y0 + th, x0:x0 + tw].astype(np.uint8), (vis_w, vis_h), interpolation=cv2.INTER_NEAREST) > 0
            if excl_sub.any():
                ov[excl_sub] = (0.5 * ov[excl_sub] + 0.5 * np.array([40, 120, 255])).astype(np.uint8)
            strip_im = Image.fromarray(np.hstack([c1_rgb, c2_rgb, ov]))
            bar = Image.new("RGB", (strip_im.width, 28), (255, 255, 255))
            ImageDraw.Draw(bar).text(
                (4, 6),
                f"{alias} {m['item']['letter']} NCC={m['ncc_l0']:.3f} MAE={m['mae_l0']:.3f} da={m['da']:+.0f} excl={100*excl_sub.mean():.0f}%",
                fill=(0, 0, 0),
            )
            full_tile = Image.new("RGB", (strip_im.width, strip_im.height + 28), (255, 255, 255))
            full_tile.paste(bar, (0, 0))
            full_tile.paste(strip_im, (0, 28))
            montage_rows.append(np.asarray(full_tile))

        kept_ink_px = int(((ink_label > 0) & (train_mask > 0) & valid_px & (~excl_mask)).sum())
        if kept_ink_px < 20:
            print(f"[verify] DROP {render_name} ({seg_id}): only {kept_ink_px} ink px remain after 18vx prize-sheet exclusion!", flush=True)
            continue

        # Write zarr, masks, labels, exclusion mask, and flat alias
        zarr_out = mix6.zarr_dir() / f"{render_name}.zarr"
        store = zarr.open_array(str(zarr_out), mode="w", shape=vol28.shape, chunks=(28, 512, 512), dtype=np.uint8, compressor=None)
        store[:] = vol28
        store.attrs["voxel_um"] = VOX_UM
        store.attrs["source_voxel_um"] = VOX_UM
        store.attrs["sampling"] = "trilinear"

        os.makedirs(test_asm.EXTRAS_MASK_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(test_asm.EXTRAS_MASK_DIR, f"{render_name}.png"), mask_u8)
        link = Path(test_asm.MASK_DIR) / f"{render_name}.png"
        if not link.is_symlink() and not link.exists():
            os.symlink(os.path.join(test_asm.EXTRAS_SUBDIR, f"{render_name}.png"), link)

        cv2.imwrite(str(REPO / "dilated_inklabels" / f"{alias}.png"), ink_label)
        cv2.imwrite(str(REPO / "train_masks" / f"{alias}.png"), train_mask)
        excl_dir = REPO / "holdout_exclusion_257"
        excl_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(excl_dir / f"{alias}.png"), excl_mask.astype(np.uint8) * 255)
        patch_png_dir = OUT_DIR / "reader_v3_patches"
        patch_png_dir.mkdir(parents=True, exist_ok=True)
        p0_v = best_ver["prob0"]
        np.save(patch_png_dir / f"{alias}_{seg_id}_prob.npy", p0_v.astype(np.float16))
        lo_p, hi_p = np.percentile(p0_v[valid_px], (50, 99.5)) if valid_px.any() else (0.25, 0.75)
        p0_01 = np.clip((p0_v - lo_p) / max(float(hi_p - lo_p), 1e-6), 0, 1)
        p0_stretch = np.where(valid_px, np.rint(p0_01 * 255).astype(np.uint8), 0)
        p0_gray_r = np.where(valid_px, np.rint((1.0 - p0_01) * 255).astype(np.uint8), 235)
        cv2.imwrite(str(patch_png_dir / f"{alias}_{seg_id}_white_on_black.png"), p0_stretch)
        cv2.imwrite(str(patch_png_dir / f"{alias}_{seg_id}_gray_r.png"), p0_gray_r)
        st_alias = test_asm.make_flat_alias(render_name, str(alias), mix6.zarr_dir().as_posix())

        verified.append({
            "alias": str(alias),
            "render": render_name,
            "segment_id": seg_id,
            "mean_ncc": round(best_ver["mean_ncc"], 4),
            "mir": best_ver["mir"],
            "rot_deg": best_ver["rot"] * 90,
            "r0": best_ver["r0"], "r1": best_ver["r1"],
            "c0": best_ver["c0"], "c1": best_ver["c1"],
            "shape": list(vol28.shape),
            "n_letters": len(kept_items),
            "letters": [m["item"]["letter"] for m in kept_items],
            "kept_ink_px": kept_ink_px,
            "excluded_px": int(excl_mask.sum()),
            "alias_status": st_alias,
        })
        print(f"[assembled] {alias} ({render_name}): shape={vol28.shape} letters={[m['item']['letter'] for m in kept_items]} "
              f"ink_px={kept_ink_px} excl_px={int(excl_mask.sum())} alias={st_alias}", flush=True)

    VERIFIED_JSON.write_text(json.dumps(verified, indent=2, ensure_ascii=False))
    print(f"[summary] {len(verified)} PHerc0257 sheets assembled ({sum(v['n_letters'] for v in verified)} verified letters) -> {VERIFIED_JSON}", flush=True)

    if montage_rows:
        # Pack diagnostic tiles into a grid
        max_w = 1800
        rows_packed, cur_row, cur_w = [], [], 0
        for tile in montage_rows:
            if cur_row and cur_w + tile.shape[1] + 12 > max_w:
                rows_packed.append(cur_row)
                cur_row, cur_w = [], 0
            cur_row.append(tile)
            cur_w += tile.shape[1] + 12
        if cur_row:
            rows_packed.append(cur_row)
        tot_h = sum(max(t.shape[0] for t in r) + 12 for r in rows_packed) + 12
        canvas = np.full((tot_h, max_w, 3), 245, dtype=np.uint8)
        y = 6
        for r in rows_packed:
            x = 6
            for t in r:
                canvas[y:y + t.shape[0], x:x + t.shape[1]] = t
                x += t.shape[1] + 12
            y += max(t.shape[0] for t in r) + 12
        Image.fromarray(canvas).save(OUT_DIR / "montage.png")
        print(f"[montage] saved {OUT_DIR / 'montage.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=("all", "screen", "build"))
    ap.add_argument("--sheet", default="hx6", choices=("hx6", "hx5"))
    ap.add_argument("--min-ncc", type=float, default=0.85)
    args = ap.parse_args()

    sheet_dir = HX6_DIR if args.sheet == "hx6" else HX5_DIR
    state_json = OUT_DIR / f"candidates_{args.sheet}.json"

    items = load_roldrop_items()
    print(f"[roldrop] loaded {len(items)} items ({sum(it['mask'] is not None for it in items)} with masks) across "
          f"{len({it['segment_id'] for it in items})} segments (sheet={args.sheet})", flush=True)

    if args.stage in ("all", "screen"):
        row_ranges = [(220, 269), (316, 940), (1055, 1230)] if args.sheet == "hx6" else [(260, 1040), (1040, 1380), (80, 260)]
        candidates = screen_sheet(items, sheet_dir, state_json, row_ranges)
    else:
        saved = json.loads(state_json.read_text())
        candidates = {int(k): v for k, v in saved["candidates"].items()}

    if args.stage in ("all", "build"):
        ranked = rank_segment_candidates(items, candidates)
        (OUT_DIR / f"ranked_segments_{args.sheet}.json").write_text(json.dumps(ranked, indent=1))
        verify_and_build(items, ranked, sheet_dir, min_ncc=args.min_ncc)


if __name__ == "__main__":
    main()
