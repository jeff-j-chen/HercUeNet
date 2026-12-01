"""Rule-compliant 3D Hann-blended sliding-cube inference, segmentation-free 3D MIPs, and oracle unrolled 2x2 scoring.

Strict competition-rule compliance:
  - Inference takes ONLY raw uint8 3D crops (<= 256^3 <= 2.40 mm) on a fixed global integer lattice.
  - Zero mesh, zero segmentation, zero external normalization stats, and zero per-scroll parameters enter inference.
  - Overlapping 3D crop predictions are combined strictly via 3D raised-cosine (Hann) weighted tiling.
  - Post-inference evaluation produces BOTH:
      1. True segmentation-free 3D visualizations (XY MIP, cross-winding XZ slice showing sheet-specific ink without
         inter-layer bleed, self-predicted 3D surfaces, and depth-colored 3D ink projection).
      2. Oracle unrolled 2x2 sheet figures + exact 2D PR-AUC / Bal50 PR-AUC / ROC-AUC by sampling the completed 3D
         prediction volume onto ground-truth tifxyz sheets (with 180-deg post-rotation on 343_letters).
"""
from __future__ import annotations

import importlib
import math
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import zarr
from scipy.ndimage import map_coordinates
from sklearn.metrics import average_precision_score, roc_auc_score

import utils.fast_figure as _ff_mod

importlib.reload(_ff_mod)
color_overlay = _ff_mod.color_overlay
colorize = _ff_mod.colorize
gray_rgb = _ff_mod.gray_rgb
orient_display = _ff_mod.orient_display
save_panel_grid = _ff_mod.save_panel_grid
from utils.ink3d_data import (
    REPO,
    SHEET_SPECS,
    RawChunkVolume3D,
    Sheet3DSpec,
    _load_label_image,
    compute_sheet_3d_frame,
    get_scroll_3d_index,
)
from utils.ink3d_model import SegmentationFreeInk3DNet


def hann_weights_3d(grid_n: int) -> np.ndarray:
    """Symmetric 3D raised-cosine (Hann) kernel on (grid_n, grid_n, grid_n); exact 3D COLA (sum=1) at 50% stride."""
    if grid_n <= 1:
        return np.ones((1, 1, 1), dtype=np.float32)
    w1 = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(grid_n, dtype=np.float64) + 0.5) / float(grid_n))
    w1 = np.maximum(w1, 1e-3).astype(np.float32)
    return np.ascontiguousarray(w1[:, None, None] * w1[None, :, None] * w1[None, None, :], dtype=np.float32)


@torch.no_grad()
def verify_competition_compliance(model: SegmentationFreeInk3DNet, device: str = "cuda") -> None:
    """Assert <=2.5mm crop size, single-crop self-containment, and bit-exact batch independence."""
    was_training = model.training
    model.eval()
    cfg = model.cfg
    max_side_mm = cfg.crop_size * 9.366 / 1000.0
    if max_side_mm > 2.50:
        raise AssertionError(f"Crop side {cfg.crop_size} vx = {max_side_mm:.3f} mm exceeds 2.50 mm rule!")

    g = torch.Generator(device="cpu").manual_seed(1234)
    crop_a = torch.randint(0, 220, (1, 1, cfg.crop_size, cfg.crop_size, cfg.crop_size), generator=g, dtype=torch.uint8).float().to(device)
    crop_b = torch.randint(0, 220, (1, 1, cfg.crop_size, cfg.crop_size, cfg.crop_size), generator=g, dtype=torch.uint8).float().to(device)

    # Test in exact IEEE float32 (temporarily disabling Ampere TF32 10-bit mantissa rounding across B=1 vs B=2)
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        out_single = model(crop_a).float()
        out_paired = model(torch.cat([crop_a, crop_b], dim=0))[:1].float()
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
    diff = float((out_single - out_paired).abs().max().item())
    if diff > 1e-4:
        raise AssertionError(f"Cross-sample leakage detected in forward(): max diff = {diff:.6f}")
    if was_training:
        model.train()


@torch.no_grad()
def _infer_crop_batch(
    model: SegmentationFreeInk3DNet,
    crops_u8: np.ndarray,
    device: str,
    tta_flips: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run single-crop 3D inference (+ optional in-crop reflection TTA) returning (ink_prob, surf_prob) in [0,1]."""
    xt = torch.from_numpy(crops_u8).to(device=device, dtype=torch.float32).unsqueeze(1)
    use_amp = device.startswith("cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        res0 = model.forward_with_aux(xt)
        p_ink = torch.sigmoid(res0["ink_logit"].float())
        p_surf = torch.sigmoid(res0["surf_logit"].float())
        if tta_flips:
            # 4-way reflection TTA strictly inside each individual 3D crop
            for flip_dims in ([-1], [-2], [-3]):
                res_f = model.forward_with_aux(torch.flip(xt, dims=flip_dims))
                p_ink = p_ink + torch.flip(torch.sigmoid(res_f["ink_logit"].float()), dims=flip_dims)
                p_surf = p_surf + torch.flip(torch.sigmoid(res_f["surf_logit"].float()), dims=flip_dims)
            p_ink = p_ink * 0.25
            p_surf = p_surf * 0.25
    return p_ink[:, 0].cpu().numpy(), p_surf[:, 0].cpu().numpy()


@torch.no_grad()
def predict_dense_3d_roi(
    model: SegmentationFreeInk3DNet,
    reader: RawChunkVolume3D,
    roi_origin_zyx: Tuple[int, int, int],
    roi_shape_zyx: Tuple[int, int, int],
    device: str = "cuda",
    batch_size: int = 4,
    tta_flips: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure segmentation-free 3D Hann-blended inference over a contiguous raw 3D bounding box.

    Returns:
      ink_grid:  (Gz, Gy, Gx) float32 3D ink probability at `subcube` resolution
      surf_grid: (Gz, Gy, Gx) float32 self-predicted 3D writing-surface probability
      raw_roi:   (Dz, Dy, Dx) uint8 raw CT sub-volume
    """
    model.eval()
    cfg = model.cfg
    crop_s, core_s, sub = cfg.crop_size, cfg.core_size, cfg.subcube
    G = core_s // sub
    stride = core_s // 2  # 50% overlap -> exact 3D Hann COLA
    pad = (crop_s - core_s) // 2
    w3d = hann_weights_3d(G)

    z0, y0, x0 = roi_origin_zyx
    Dz = max(core_s, ((roi_shape_zyx[0] + sub - 1) // sub) * sub)
    Dy = max(core_s, ((roi_shape_zyx[1] + sub - 1) // sub) * sub)
    Dx = max(core_s, ((roi_shape_zyx[2] + sub - 1) // sub) * sub)
    Gz, Gy, Gx = Dz // sub, Dy // sub, Dx // sub

    ink_sum = np.zeros((Gz, Gy, Gx), dtype=np.float32)
    surf_sum = np.zeros((Gz, Gy, Gx), dtype=np.float32)
    w_sum = np.zeros((Gz, Gy, Gx), dtype=np.float32)

    def _starts(span: int):
        s = list(range(0, max(1, span - core_s + 1), stride))
        if s[-1] != span - core_s:
            s.append(max(0, span - core_s))
        return sorted(set(s))

    coords = [(oz, oy, ox) for oz in _starts(Dz) for oy in _starts(Dy) for ox in _starts(Dx)]
    for i in range(0, len(coords), batch_size):
        batch_c = coords[i:i + batch_size]
        crops = np.stack([
            reader.read_box(z0 + oz - pad, y0 + oy - pad, x0 + ox - pad, crop_s, crop_s, crop_s)
            for oz, oy, ox in batch_c
        ], axis=0)
        p_ink, p_surf = _infer_crop_batch(model, crops, device=device, tta_flips=tta_flips)
        for b, (oz, oy, ox) in enumerate(batch_c):
            gz, gy, gx = oz // sub, oy // sub, ox // sub
            ink_sum[gz:gz + G, gy:gy + G, gx:gx + G] += p_ink[b] * w3d
            surf_sum[gz:gz + G, gy:gy + G, gx:gx + G] += p_surf[b] * w3d
            w_sum[gz:gz + G, gy:gy + G, gx:gx + G] += w3d

    ink_grid = ink_sum / np.maximum(w_sum, 1e-6)
    surf_grid = surf_sum / np.maximum(w_sum, 1e-6)
    raw_roi = reader.read_box(z0, y0, x0, Dz, Dy, Dx)
    return ink_grid, surf_grid, raw_roi


def render_segmentation_free_3d_figure(
    run_name: str,
    tag: str,
    ink_grid: np.ndarray,
    surf_grid: np.ndarray,
    vis_mask_grid: np.ndarray,
    raw_roi: np.ndarray,
    subcube: int,
    out_png: Path,
) -> None:
    """Render a crystal-clear 1152x1152-per-panel 2x2 3D Volume & Masking Diagnostic:
      [0, 0] Cross-Winding XZ GT Masking (Red=Ink, Cyan=Blank Sheet, Gold=Verso Neg, Gray=Excluded mask=0)
      [0, 1] Cross-Winding XZ Blind 3D Prediction (Cyan=Pred Surface, Red=Pred Surface-Gated Ink)
      [1, 0] Seg-Free Thin-Slab 3D Ink MIP (XY view, white=0 .. black=1)
      [1, 1] Cross-Winding XZ In-Crop Self-Predicted 3D Surfaces (SurfF1 map, 0..1)
    """
    PANEL = 1152  # Wide panels so titles never overlap!
    Dz, Dy, Dx = raw_roi.shape
    Gz, Gy, Gx = ink_grid.shape
    gated_ink = ink_grid * np.clip(surf_grid, 0.0, 1.0)

    mid_gy = Gy // 2
    mid_y = min(Dy - 1, mid_gy * subcube + subcube // 2)
    ct_xz = cv2.resize(raw_roi[:, mid_y, :], (PANEL, PANEL), interpolation=cv2.INTER_LINEAR)
    ct_xz_rgb = gray_rgb(ct_xz)

    # 1. [0, 0] Exact 3D Ground-Truth Supervision & Masking Map on Cross-Winding XZ Slice
    vm_xz = cv2.resize(vis_mask_grid[:, mid_gy, :], (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
    gt_layers = [
        (vm_xz == 2, (0, 185, 255)),     # Cyan = Supervised Same-Sheet Blank Papyrus (y=0, mask=1)
        (vm_xz == 3, (255, 205, 0)),     # Gold = Supervised Blank Verso Backside (y=0, mask=1)
        (vm_xz == 1, (245, 30, 30)),     # Red  = Supervised Positive Recto Ink (y=1, mask=1)
    ]
    gt_xz_rgb = color_overlay(ct_xz_rgb, gt_layers, alpha=0.62)

    # 2. [0, 1] Model's Blind 3D Prediction on the EXACT SAME Cross-Winding XZ Slice
    ink_xz = cv2.resize(gated_ink[:, mid_gy, :], (PANEL, PANEL), interpolation=cv2.INTER_LINEAR)
    surf_xz = cv2.resize(surf_grid[:, mid_gy, :], (PANEL, PANEL), interpolation=cv2.INTER_LINEAR)
    on_s = surf_xz > 0.45
    # Highlight top predicted ink above calibrated threshold (at least 0.45, or 85th percentile on predicted surfaces)
    s_vals = ink_xz[on_s]
    ink_thr = max(0.45, float(np.percentile(s_vals, 85.0))) if s_vals.size > 20 else 0.50
    pred_ink_mask = on_s & (ink_xz >= ink_thr)
    pred_xz_rgb = color_overlay(
        ct_xz_rgb,
        [(on_s & (~pred_ink_mask), (0, 160, 230)), (pred_ink_mask, (250, 35, 35))],
        alpha=0.58,
    )

    # 3. [1, 0] Segmentation-Free Thin-Slab XY MIP around center Z (+/- 6 cells = +/- 24 vx) in clean gray_r
    z_lo = max(0, Gz // 2 - max(4, 24 // subcube))
    z_hi = min(Gz, Gz // 2 + max(4, 24 // subcube) + 1)
    mip_xy = gated_ink[z_lo:z_hi].max(axis=0)
    mip_xy_rgb = cv2.resize(
        colorize(mip_xy, cmap="gray_r", vmin=0.0, vmax=1.0),
        (PANEL, PANEL), interpolation=cv2.INTER_NEAREST,
    )

    # 4. [1, 1] Self-Predicted 3D Writing-Surface Probability Map (XZ view)
    surf_map_rgb = cv2.resize(
        colorize(surf_grid[:, mid_gy, :], cmap="viridis", vmin=0.0, vmax=1.0),
        (PANEL, PANEL), interpolation=cv2.INTER_LINEAR,
    )

    rows = [
        [
            (f"{tag} XZ Masking (Red=Ink, Cyan=Blank, Gold=Verso, Gray=Masked)", gt_xz_rgb, cv2.INTER_NEAREST, None),
            (f"{run_name} | {tag} XZ Blind Pred (Blue=Surf, Red=Ink>={ink_thr:.2f})", pred_xz_rgb, cv2.INTER_LINEAR, None),
        ],
        [
            (f"{tag} — Seg-Free Thin-Slab 3D Ink MIP (XY, white=0..black=1)", mip_xy_rgb, cv2.INTER_NEAREST, None),
            (f"{tag} — In-Crop Self-Predicted 3D Surfaces (XZ, 0..1)", surf_map_rgb, cv2.INTER_LINEAR, None),
        ],
    ]
    out_png.parent.mkdir(parents=True, exist_ok=True)
    save_panel_grid(rows, (PANEL, PANEL), str(out_png), gap_px=24)


@torch.no_grad()
def evaluate_sheet_from_blind_3d_tiling(
    run_name: str,
    model: SegmentationFreeInk3DNet,
    sheet_name: str,
    out_dir: Path,
    device: str = "cuda",
    batch_size: int = 12,
    tta_flips: bool = False,
    max_eval_dim_px: int = 1280,
    verso_negatives: bool = False,
) -> dict:
    """Tile fixed global-lattice 3D raw crops (ZERO mesh/normal/stats passed to model!), blend with 3D Hann COLA,
    then project the completed 3D ink volume onto `sheet_name`'s ground-truth surface to score PR-AUC & render 2x2."""
    model.eval()
    spec: Sheet3DSpec = SHEET_SPECS[sheet_name]
    cfg = model.cfg
    crop_s, core_s, sub = cfg.crop_size, cfg.core_size, cfg.subcube
    G = core_s // sub
    stride = core_s // 2  # 50% overlap on global scroll coordinate lattice
    pad = (crop_s - core_s) // 2
    w3d = hann_weights_3d(G)

    frame = compute_sheet_3d_frame(spec, stride_px=4)
    lbl_full = _load_label_image(spec.sid) > 127
    tm_path = REPO / "train_masks" / f"{spec.sid}.png"
    tm_full = (cv2.imread(str(tm_path), cv2.IMREAD_GRAYSCALE) > 0) if tm_path.exists() else np.ones_like(lbl_full)
    msk_path = REPO / "masks" / f"{spec.sid}.png"
    msk_full = (cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE) > 0) if msk_path.exists() else np.ones_like(lbl_full)

    # Bound 2D sheet window around labeled ink (+ margin) if huge so evaluation stays fast & focused on text
    H_f, W_f = lbl_full.shape
    iy, ix = np.where(lbl_full)
    y0_px = max(0, int(iy.min()) - 192)
    y1_px = min(H_f, int(iy.max()) + 192)
    x0_px = max(0, int(ix.min()) - 192)
    x1_px = min(W_f, int(ix.max()) + 192)
    if (y1_px - y0_px) > max_eval_dim_px:
        # Keep the validation (~tm) end + adjacent train region so held-out validation is fully preserved!
        va_y, _ = np.where(lbl_full & (~tm_full))
        yc = int(np.median(va_y)) if len(va_y) > 0 else (y0_px + y1_px) // 2
        y0_px = max(0, min(H_f - max_eval_dim_px, yc - max_eval_dim_px // 2))
        y1_px = min(H_f, y0_px + max_eval_dim_px)
    if (x1_px - x0_px) > max_eval_dim_px:
        _, va_x = np.where(lbl_full & (~tm_full))
        xc = int(np.median(va_x)) if len(va_x) > 0 else (x0_px + x1_px) // 2
        x0_px = max(0, min(W_f - max_eval_dim_px, xc - max_eval_dim_px // 2))
        x1_px = min(W_f, x0_px + max_eval_dim_px)

    max_sy = min(frame["valid"].shape[0], H_f // 4)
    max_sx = min(frame["valid"].shape[1], W_f // 4)
    s0_y = max(0, min(y0_px // 4, max_sy - 1))
    s1_y = max(s0_y + 1, min(y1_px // 4, max_sy))
    s0_x = max(0, min(x0_px // 4, max_sx - 1))
    s1_x = max(s0_x + 1, min(x1_px // 4, max_sx))
    y0_px, y1_px = s0_y * 4, s1_y * 4
    x0_px, x1_px = s0_x * 4, s1_x * 4
    pts_roi = frame["pts_zyx"][s0_y:s1_y, s0_x:s1_x]
    nrm_roi = frame["n_zyx"][s0_y:s1_y, s0_x:s1_x]
    val_roi = frame["valid"][s0_y:s1_y, s0_x:s1_x]

    # Collect EVERY global-lattice 3D window (kz*stride, ky*stride, kx*stride) whose core_s^3 box covers pts_roi +/- 3 vx!
    # Because windows lie on the scroll-global integer lattice, the model receives ZERO cue about sheet position/angle,
    # and 3D Hann COLA at pts_roi is bit-exact with tiling the entire scroll!
    valid_pts = pts_roi[val_roi]
    needed_windows = set()
    for delta in (-3.0, 3.0):
        shifted = valid_pts + delta
        base_k = np.floor(shifted / float(stride)).astype(np.int32)
        for dz_k in (-1, 0):
            for dy_k in (-1, 0):
                for dx_k in (-1, 0):
                    ks = base_k + np.array([dz_k, dy_k, dx_k], dtype=np.int32)
                    # Encode into int64 for fast deduplication
                    codes = (ks[:, 0].astype(np.int64) + 10000) * 100_000_000 + (ks[:, 1].astype(np.int64) + 10000) * 10_000 + (ks[:, 2].astype(np.int64) + 10000)
                    for u in np.unique(codes).tolist():
                        kz = (u // 100_000_000) - 10000
                        rem = u % 100_000_000
                        ky = (rem // 10_000) - 10000
                        kx = (rem % 10_000) - 10000
                        needed_windows.add((int(kz * stride), int(ky * stride), int(kx * stride)))

    win_list = sorted(needed_windows)
    reader = RawChunkVolume3D(spec.vol_cache_key or spec.scroll_key, spec.vol_shape, max_cached_chunks=160)

    # Sparse brick accumulator keyed by subcube block (bz, by, bx) of size (G, G, G) at origin (bz*core_s, by*core_s, bx*core_s)?
    # Even simpler & O(1): accumulate on subcube-grid blocks of size 16x16x16! Since stride = core_s // 2 = (G//2)*sub,
    # every window starts at subcube index (oz // sub, oy // sub, ox // sub), which is a multiple of G // 2!
    H_half = G // 2
    half_sum: Dict[Tuple[int, int, int], np.ndarray] = {}
    half_w: Dict[Tuple[int, int, int], np.ndarray] = {}

    for i in range(0, len(win_list), batch_size):
        batch_w = win_list[i:i + batch_size]
        crops = np.stack([
            reader.read_box(oz - pad, oy - pad, ox - pad, crop_s, crop_s, crop_s)
            for oz, oy, ox in batch_w
        ], axis=0)
        p_ink, _ = _infer_crop_batch(model, crops, device=device, tta_flips=tta_flips)
        for b, (oz, oy, ox) in enumerate(batch_w):
            hz0, hy0, hx0 = oz // stride, oy // stride, ox // stride
            for dz_h in (0, 1):
                sz = slice(dz_h * H_half, (dz_h + 1) * H_half)
                for dy_h in (0, 1):
                    sy = slice(dy_h * H_half, (dy_h + 1) * H_half)
                    for dx_h in (0, 1):
                        sx = slice(dx_h * H_half, (dx_h + 1) * H_half)
                        key = (hz0 + dz_h, hy0 + dy_h, hx0 + dx_h)
                        w_sub = w3d[sz, sy, sx]
                        p_sub = p_ink[b, sz, sy, sx] * w_sub
                        if key in half_sum:
                            half_sum[key] += p_sub
                            half_w[key] += w_sub
                        else:
                            half_sum[key] = p_sub.copy()
                            half_w[key] = w_sub.copy()

    # Finalize normalized 3D probability bricks (H_half, H_half, H_half)
    half_prob: Dict[Tuple[int, int, int], np.ndarray] = {
        k: half_sum[k] / np.maximum(half_w[k], 1e-6) for k in half_sum
    }

    # Oracle post-inference sampling: trilinearly interpolate the 3D probability grid across the thin sheet slab!
    Hs, Ws = val_roi.shape
    pmap = np.full((Hs, Ws), np.nan, dtype=np.float32)
    flat_v = np.flatnonzero(val_roi)
    pts_v = pts_roi.reshape(-1, 3)[flat_v]
    nrm_v = nrm_roi.reshape(-1, 3)[flat_v]

    def _lookup_bricks(gi_int: np.ndarray) -> np.ndarray:
        hk = np.floor_divide(gi_int, H_half)
        li = gi_int - hk * H_half
        codes = (hk[:, 0].astype(np.int64) + 10000) * 100_000_000 + (hk[:, 1].astype(np.int64) + 10000) * 10_000 + (hk[:, 2].astype(np.int64) + 10000)
        order = np.argsort(codes, kind="stable")
        sc = codes[order]
        uniq, starts = np.unique(sc, return_index=True)
        starts_l = list(starts) + [len(sc)]
        vals = np.zeros(len(gi_int), dtype=np.float32)
        for u, s, e in zip(uniq.tolist(), starts_l[:-1], starts_l[1:]):
            kz = (u // 100_000_000) - 10000
            rem = u % 100_000_000
            ky = (rem // 10_000) - 10000
            kx = (rem % 10_000) - 10000
            brick = half_prob.get((kz, ky, kx))
            if brick is None:
                continue
            sel = order[s:e]
            vals[sel] = brick[li[sel, 0], li[sel, 1], li[sel, 2]]
        return vals

    best_p = np.zeros(len(flat_v), dtype=np.float32)
    slab_offs = (-0.8, 0.0, 0.8) if sub <= 2 else (-1.5, 0.0, 1.5)
    for dn in slab_offs:
        # Continuous grid coordinate where cell center (iz, iy, ix) sits at (iz + 0.5) * sub
        gc = (pts_v + dn * nrm_v) / float(sub) - 0.5
        g0 = np.floor(gc).astype(np.int32)
        f = (gc - g0).astype(np.float32)
        interp_v = np.zeros(len(flat_v), dtype=np.float32)
        for dz_c in (0, 1):
            wz = f[:, 0] if dz_c else (1.0 - f[:, 0])
            for dy_c in (0, 1):
                wy = wz * (f[:, 1] if dy_c else (1.0 - f[:, 1]))
                for dx_c in (0, 1):
                    wxyz = wy * (f[:, 2] if dx_c else (1.0 - f[:, 2]))
                    interp_v += wxyz * _lookup_bricks(g0 + np.array([dz_c, dy_c, dx_c], dtype=np.int32))
        best_p = np.maximum(best_p, interp_v)
    pmap.reshape(-1)[flat_v] = best_p

    # Extract full-pixel-resolution raw composite CT (max 8 depths) & center-depth CT slice for exact 2x2 parity!
    H_px, W_px = y1_px - y0_px, x1_px - x0_px
    msk_px = msk_full[y0_px:y1_px, x0_px:x1_px]
    surf_zarr_p = REPO / "ves_zarrs2" / f"{spec.sid}.zarr"
    sd_p = REPO / "surface_labels" / spec.sid / "depth.npy"
    if surf_zarr_p.is_dir():
        z_vol = zarr.open(str(surf_zarr_p), mode="r")
        raw_sub = np.asarray(z_vol[:, y0_px:y1_px, x0_px:x1_px], dtype=np.float32)
        Z_v = raw_sub.shape[0]
        if sd_p.exists():
            sd_crop = np.load(sd_p, mmap_mode="r")[y0_px:y1_px, x0_px:x1_px]
            v_sd = (sd_crop != 255) & msk_px
            med_c = int(np.median(sd_crop[v_sd])) if v_sd.any() else (Z_v // 2)
            c_map = np.clip(np.where(sd_crop != 255, sd_crop.astype(np.int32), med_c), 3, max(3, Z_v - 5))
        else:
            c_map = np.full((H_px, W_px), Z_v // 2, dtype=np.int32)
        comp_f = np.zeros((H_px, W_px), dtype=np.float32)
        for off_z in range(-3, 5):  # exact 8 depths: [c-3 .. c+4]
            idx_z = np.clip(c_map + off_z, 0, Z_v - 1)[None, :, :]
            comp_f = np.maximum(comp_f, np.take_along_axis(raw_sub, idx_z, axis=0)[0])
        cent_f = np.take_along_axis(raw_sub, c_map[None, :, :], axis=0)[0]

        def _u8_px(a: np.ndarray) -> np.ndarray:
            vals = a[msk_px & (a > 0)]
            lo, hi = np.percentile(vals, [1.0, 99.0]) if vals.size > 0 else (0.0, 255.0)
            u = np.clip((a - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
            u8 = (u * 255.0).round().astype(np.uint8)
            u8[~msk_px] = 0
            return u8

        comp_u8_px, cent_u8_px = _u8_px(comp_f), _u8_px(cent_f)
    else:
        ct_cent = np.zeros((Hs, Ws), dtype=np.float32)
        ct_comp = np.zeros((Hs, Ws), dtype=np.float32)
        for dn in (-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5):  # 8 depths
            q = np.rint(pts_v + dn * nrm_v).astype(np.int32)
            zc, yc, xc = q[:, 0] // 128, q[:, 1] // 128, q[:, 2] // 128
            codes = zc.astype(np.int64) * 1_000_000 + yc.astype(np.int64) * 1_000 + xc.astype(np.int64)
            order = np.argsort(codes, kind="stable")
            sc = codes[order]
            uniq, starts = np.unique(sc, return_index=True)
            starts_l = list(starts) + [len(sc)]
            sl_v = np.zeros(len(flat_v), dtype=np.float32)
            for u, s, e in zip(uniq.tolist(), starts_l[:-1], starts_l[1:]):
                ch = reader._get_chunk(int(u // 1_000_000), int((u % 1_000_000) // 1_000), int(u % 1_000))
                if ch is None:
                    continue
                sel = order[s:e]
                sl_v[sel] = ch[q[sel, 0] % 128, q[sel, 1] % 128, q[sel, 2] % 128]
            ct_comp.reshape(-1)[flat_v] = np.maximum(ct_comp.reshape(-1)[flat_v], sl_v)
            if abs(dn + 0.5) < 1e-6:
                ct_cent.reshape(-1)[flat_v] = sl_v

        def _u8_grid(a: np.ndarray) -> np.ndarray:
            vals = a[val_roi & (a > 0)]
            lo, hi = np.percentile(vals, [1.0, 99.0]) if vals.size > 0 else (0.0, 255.0)
            u = np.clip((a - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
            u8 = (u * 255.0).round().astype(np.uint8)
            u8[~val_roi] = 0
            return cv2.resize(u8, (W_px, H_px), interpolation=cv2.INTER_LINEAR)

        comp_u8_px, cent_u8_px = _u8_grid(ct_comp), _u8_grid(ct_cent)

    # Score Train & Held-Out Valid 2D sheet metrics at 4px resolution
    lbl_px = lbl_full[y0_px:y1_px, x0_px:x1_px]
    tm_px = tm_full[y0_px:y1_px, x0_px:x1_px]
    lbl_4 = lbl_px.reshape(Hs, 4, Ws, 4).any(axis=(1, 3))
    tm_4 = tm_px.reshape(Hs, 4, Ws, 4).all(axis=(1, 3))
    ok_4 = val_roi & np.isfinite(pmap) & msk_px.reshape(Hs, 4, Ws, 4).any(axis=(1, 3))

    def _calc(sel: np.ndarray) -> dict:
        if int(sel.sum()) < 20 or len(np.unique(lbl_4[sel])) < 2:
            return {"n_cells": int(sel.sum()), "raw_pr_auc": 0.0, "bal50_pr_auc": 0.0, "roc_auc": 0.0}
        y = lbl_4[sel].astype(int)
        p = pmap[sel].astype(np.float32)
        pos, neg = int((y == 1).sum()), int((y == 0).sum())
        wb = np.where(y == 1, 1.0, float(pos) / max(float(neg), 1.0))
        return {
            "n_cells": int(y.size),
            "pos_rate": round(float(y.mean()), 4),
            "raw_pr_auc": round(float(average_precision_score(y, p)), 4),
            "bal50_pr_auc": round(float(average_precision_score(y, p, sample_weight=wb)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
        }

    stats = {
        "sheet": sheet_name,
        "sid": spec.sid,
        "n_3d_windows": len(win_list),
        "train": _calc(ok_4 & tm_4) if not spec.holdout_only else {},
        "valid": _calc(ok_4 if spec.holdout_only else (ok_4 & (~tm_4))),
        "full": _calc(ok_4),
    }

    # Compose exact full-resolution 2x2 figure matching visualize_paris2_and_343.py:
    #   [0, 0] raw ink prediction                           | [0, 1] raw composite ct (max 8 depths)
    #   [1, 0] overlayed ink prediction with labels         | [1, 1] raw ct (center depth only)
    disp_pred = orient_display(pmap, spec.sid)
    disp_comp = orient_display(comp_u8_px, spec.sid)
    disp_cent = orient_display(cent_u8_px, spec.sid)
    cell_hw = disp_comp.shape

    pred_tile_rgb = colorize(disp_pred, cmap="gray_r", bad_rgb=(0.78, 0.86, 0.95), vmin=0.0, vmax=1.0)
    pred_full_rgb = cv2.resize(pred_tile_rgb, (cell_hw[1], cell_hw[0]), interpolation=cv2.INTER_NEAREST)

    disp_lbl_px = orient_display(lbl_px, spec.sid)
    disp_tm_px = orient_display(tm_px, spec.sid)
    if spec.holdout_only:
        layers = [(disp_lbl_px, (0, 166, 242))]
        outline = None
        ov_title = f"{sheet_name} | overlayed ink prediction + labels (cyan: unseen holdout)"
    else:
        layers = [(disp_lbl_px & disp_tm_px, (230, 25, 25)), (disp_lbl_px & (~disp_tm_px), (0, 166, 242))]
        outline = disp_tm_px
        ov_title = f"{sheet_name} | overlayed ink prediction + labels (red: train, cyan: held-out)"
    ov_rgb = color_overlay(pred_full_rgb, layers, alpha=0.45)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_2x2 = out_dir / f"{sheet_name}_oracle_unrolled_2x2.png"
    rows = [
        [
            (f"{run_name} | {sheet_name} — raw ink prediction", pred_full_rgb, cv2.INTER_NEAREST, None),
            (f"{sheet_name} — raw composite ct (max 8 depths)", gray_rgb(disp_comp), cv2.INTER_AREA, spec.voxel_um),
        ],
        [
            (ov_title, ov_rgb, cv2.INTER_NEAREST, None, outline),
            (f"{sheet_name} — raw ct (center depth only)", gray_rgb(disp_cent), cv2.INTER_AREA, spec.voxel_um),
        ],
    ]
    save_panel_grid(rows, cell_hw, str(out_2x2), gap_px=24)

    # ALSO render the 1152x1152 2x2 3D Volume & Ground-Truth Masking Diagnostic on a 128x192x192 raw 3D block!
    va_ink_pts = pts_roi[val_roi & lbl_4 & (np.ones_like(tm_4) if spec.holdout_only else (~tm_4))]
    if len(va_ink_pts) == 0:
        va_ink_pts = pts_roi[val_roi & lbl_4]
    center_3d = va_ink_pts[len(va_ink_pts) // 2]
    roi_sz = (128, 192, 192)
    roi_lo = (
        ((int(center_3d[0]) - roi_sz[0] // 2) // core_s) * core_s,
        ((int(center_3d[1]) - roi_sz[1] // 2) // core_s) * core_s,
        ((int(center_3d[2]) - roi_sz[2] // 2) // core_s) * core_s,
    )
    ink_g3, surf_g3, raw_g3 = predict_dense_3d_roi(
        model, reader, roi_lo, roi_sz, device=device, batch_size=batch_size, tta_flips=False,
    )
    # Lift exact 3D ground-truth supervision/masking map over the same roi_lo..roi_sz block for [0,0] visual verification!
    idx_vis = get_scroll_3d_index(f"vis_{sheet_name}", [sheet_name])
    vis_mask_g3 = np.zeros_like(ink_g3, dtype=np.uint8)
    for oz in range(0, raw_g3.shape[0], core_s):
        for oy in range(0, raw_g3.shape[1], core_s):
            for ox in range(0, raw_g3.shape[2], core_s):
                rc_sub = raw_g3[oz:oz + core_s, oy:oy + core_s, ox:ox + core_s]
                if rc_sub.shape != (core_s, core_s, core_s):
                    continue
                *_, vc_sub = idx_vis.lift_targets_for_box(
                    (roi_lo[0] + oz, roi_lo[1] + oy, roi_lo[2] + ox),
                    core_s, sub, rc_sub, is_train=False, verso_negatives=verso_negatives, return_vis_codes=True,
                )
                # Also overlay train-split codes if this ROI spans the train/held-out border!
                *_, vc_tr = idx_vis.lift_targets_for_box(
                    (roi_lo[0] + oz, roi_lo[1] + oy, roi_lo[2] + ox),
                    core_s, sub, rc_sub, is_train=True, verso_negatives=verso_negatives, return_vis_codes=True,
                )
                gz, gy, gx = oz // sub, oy // sub, ox // sub
                vis_mask_g3[gz:gz + G, gy:gy + G, gx:gx + G] = np.where(vc_sub > 0, vc_sub, vc_tr)

    render_segmentation_free_3d_figure(
        run_name, sheet_name, ink_g3, surf_g3, vis_mask_g3, raw_g3, subcube=sub,
        out_png=out_dir / f"{sheet_name}_segfree_3d_mips.png",
    )
    return stats
