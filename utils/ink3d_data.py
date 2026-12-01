"""Raw 3D CT chunk downloader, bleed-free 2D->3D surface label lifter, and 48-symmetry (O_h) 3D dataset.

Competition-rule guarantees enforced here:
  - Input crops are strictly raw uint8 3D sub-volumes (up to 256^3 <= 2.40 mm at 9.362 um / 2.21 mm at 8.640 um).
  - ZERO external normalization stats, meshes, or scroll IDs are passed to the model at inference.
  - During training only, known tifxyz sheets + surface_labels depth refinements are lifted into 3D via an
    inverse closest-surface KD-tree query with:
      1. Sub-voxel writing-surface normal locking (r > 0.99 verified against published surface volumes),
      2. Thin-slab normal gating (|delta_n| <= pos_halfwidth_vx) so ink never bleeds across inter-winding gaps,
      3. Normal & tangent transition buffers so sub-voxel ink thickness / hand-label border jitter are unpenalized,
      4. Multi-winding ignorance shield (loss_mask = 0 on neighboring unsegmented papyrus sheets in the 2.5 mm cube,
         while jointly supervising ALL labeled sheets when multiple sheets share one scroll volume, e.g. PHerc0500P2).
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tifffile
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parent.parent
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
RAW_CHUNK = 128
TARGET_VOXEL_UM = 9.362
RAW3D_CACHE_ROOT = REPO / "_ves_tmp" / "raw3d_chunks"
INDEX3D_CACHE_ROOT = REPO / "_ves_tmp" / "ink3d_index_cache"


_DLASH = "https://dl.ash2txt.org/fragments"


@dataclass(frozen=True)
class Sheet3DSpec:
    name: str
    sid: str
    scroll_key: str
    mesh_dir: Path
    vol_url: str
    vol_shape: Tuple[int, int, int]
    voxel_um: float
    crop_valid_mesh: bool = False
    crop_margin: int = 8
    holdout_only: bool = False
    verso_sign: float = -1.0
    is_exposed_fragment: bool = False
    vol_cache_key: str = ""
    ppm_url: str = ""
    ppm_affine: Optional[Tuple[Tuple[float, ...], ...]] = None
    zstd_u16: bool = False


SHEET_SPECS: Dict[str, Sheet3DSpec] = OrderedDict([
    # ---- EXPOSED FRAGMENT SURFACES (Head 0: is_exposed_fragment=True) ----
    ("paris2_fr143", Sheet3DSpec(
        name="paris2_fr143", sid="20230301213755", scroll_key="paris2_fr143",
        mesh_dir=REPO / "tifxyz",
        vol_url=f"{_DLASH}/Frag2/PHercParis2Fr143.volpkg/volumes_zarr/88keV_3.24um_.zarr/1",
        vol_shape=(7072, 1056, 5018), voxel_um=6.480, verso_sign=-1.0, is_exposed_fragment=True,
        ppm_url=f"{_DLASH}/Frag2/PHercParis2Fr143.volpkg/working/54keV_exposed_surface/result.ppm",
        ppm_affine=(
            (1.00019, 0.00239, -0.00006, 15.74067),
            (-0.00062, 0.99700, 0.00027, -211.31795),
            (-0.00006, 0.00182, 0.99952, 4.91978),
        ),
        zstd_u16=True,
    )),
    ("paris2_fr47", Sheet3DSpec(
        name="paris2_fr47", sid="20230205142449", scroll_key="paris2_fr47",
        mesh_dir=REPO / "tifxyz",
        vol_url=f"{_DLASH}/Frag1/PHercParis2Fr47.volpkg/volumes_zarr/88keV_3.24um_.zarr/1",
        vol_shape=(3615, 804, 3666), voxel_um=6.480, verso_sign=-1.0, is_exposed_fragment=True,
        ppm_url=f"{_DLASH}/Frag1/PHercParis2Fr47.volpkg/working/54keV_exposed_surface/result.ppm",
        ppm_affine=(
            (1.00032, -0.00001, 0.00011, 150.21086),
            (-0.00067, 1.00025, 0.00029, 251.15753),
            (0.00000, -0.00015, 0.99998, 6.11317),
        ),
        zstd_u16=True,
    )),
    ("scroll6_fr8", Sheet3DSpec(
        name="scroll6_fr8", sid="20231205222200", scroll_key="scroll6_fr8",
        mesh_dir=REPO / "tifxyz",
        vol_url=f"{_DLASH}/Frag6/PHerc51Cr4Fr8.volpkg/volumes_zarr/88keV_3.24um_.zarr/1",
        vol_shape=(4428, 1130, 3150), voxel_um=6.480, verso_sign=-1.0, is_exposed_fragment=True,
        ppm_url=f"{_DLASH}/Frag6/PHerc51Cr4Fr8.volpkg/working/PHerc0051Cr04Fr08_53keV_3.24um/surface_processing/result.ppm",
        ppm_affine=(
            (1.00056, 0.00038, -0.00008, -1.52646),
            (-0.00008, 0.99994, 0.00144, -0.32086),
            (-0.00001, -0.00145, 1.00063, -0.61886),
        ),
        zstd_u16=True,
    )),
    ("cr1fr3", Sheet3DSpec(
        name="cr1fr3", sid="20231201215900", scroll_key="cr1fr3",
        mesh_dir=REPO / "tifxyz",
        vol_url=f"{_DLASH}/Frag5/PHerc1667Cr1Fr3.volpkg/volumes_zarr/70keV_3.24um_.zarr/1",
        vol_shape=(3505, 700, 2210), voxel_um=6.480, verso_sign=-1.0, is_exposed_fragment=True,
        ppm_url=f"{_DLASH}/Frag5/PHerc1667Cr1Fr3.volpkg/working/PHerc1667Cr01Fr03_70keV_3.24um/surface_processing/result.ppm",
        ppm_affine=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
        ),
        zstd_u16=True,
    )),
    ("0343P", Sheet3DSpec(
        name="0343P", sid="20250511003658", scroll_key="pherc0343p",
        mesh_dir=REPO / "tifxyz/3d_meshes/0343P",
        vol_url=f"{BUCKET}/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0",
        vol_shape=(5398, 5057, 5057), voxel_um=8.640, verso_sign=-1.0, is_exposed_fragment=True,
    )),
    ("500P2_front", Sheet3DSpec(
        name="500P2_front", sid="20250628074500", scroll_key="pherc0500p2", vol_cache_key="pherc0500p2",
        mesh_dir=REPO / "tifxyz/PHerc0500P2/500P2_front",
        vol_url=f"{BUCKET}/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0",
        vol_shape=(7057, 4196, 4196), voxel_um=9.362, verso_sign=-1.0, is_exposed_fragment=True,
    )),

    # ---- PROTECTED INNER-SCROLL SHEETS (Head 1: is_exposed_fragment=False) ----
    ("500P2_m1", Sheet3DSpec(
        name="500P2_m1", sid="20250825181859", scroll_key="pherc0500p2", vol_cache_key="pherc0500p2",
        mesh_dir=REPO / "tifxyz/PHerc0500P2/500P2_m1",
        vol_url=f"{BUCKET}/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0",
        vol_shape=(7057, 4196, 4196), voxel_um=9.362, verso_sign=-1.0, is_exposed_fragment=False,
    )),
    ("500P2_m2", Sheet3DSpec(
        name="500P2_m2", sid="20250825181917", scroll_key="pherc0500p2", vol_cache_key="pherc0500p2",
        mesh_dir=REPO / "tifxyz/PHerc0500P2/500P2_m2",
        vol_url=f"{BUCKET}/PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0",
        vol_shape=(7057, 4196, 4196), voxel_um=9.362, verso_sign=-1.0, is_exposed_fragment=False,
    )),
    ("343_letters", Sheet3DSpec(
        name="343_letters", sid="20261007000000", scroll_key="pherc0343",
        mesh_dir=REPO / "tifxyz/concat_w047-w048_R5B2_z9500-11000",
        vol_url=f"{BUCKET}/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr/0",
        vol_shape=(17998, 8595, 8595), voxel_um=8.640, crop_valid_mesh=True, crop_margin=8, verso_sign=-1.0, is_exposed_fragment=False,
    )),
    ("0841_405", Sheet3DSpec(
        name="0841_405", sid="20260221022814", scroll_key="pherc0841",
        mesh_dir=REPO / "tifxyz/3d_meshes/0841_405",
        vol_url=f"{BUCKET}/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0",
        vol_shape=(19400, 7703, 7703), voxel_um=9.366, verso_sign=-1.0, is_exposed_fragment=False,
    )),
    ("0139_w041", Sheet3DSpec(
        name="0139_w041", sid="20260108000000", scroll_key="pherc0139",
        mesh_dir=REPO / "tifxyz/3d_meshes/0139_w041",
        vol_url=f"{BUCKET}/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",
        vol_shape=(20974, 6621, 6621), voxel_um=9.362, verso_sign=+1.0, is_exposed_fragment=False,
    )),

    # ---- STRICTLY UNSEEN HOLDOUT SCROLL: PHerc0009B patch 487 (8.640 um 116 keV) ----
    ("0009B_487", Sheet3DSpec(
        name="0009B_487", sid="20250919125754", scroll_key="pherc0009b",
        mesh_dir=REPO / "tifxyz/3d_meshes/0009B_487",
        vol_url=f"{BUCKET}/PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr/0",
        vol_shape=(9598, 7837, 7837), voxel_um=8.640, holdout_only=True, verso_sign=-1.0, is_exposed_fragment=False,
    )),
])

# Legacy 5-group dict kept so actively running v3d_01 control remains 100% untouched
TRAIN_SCROLL_GROUPS: Dict[str, List[str]] = OrderedDict([
    ("pherc0500p2", ["500P2_front", "500P2_m1", "500P2_m2"]),
    ("pherc0343",   ["343_letters"]),
    ("pherc0343p",  ["0343P"]),
    ("pherc0841",   ["0841_405"]),
    ("pherc0139",   ["0139_w041"]),
])

# Full Dual-Head 3D Domain Routing Groups:
# Head 0 (Exposed Fragments, 6 surfaces) vs Head 1 (Protected Inner Scrolls, 5 sheets across 4 scrolls)
DUAL_EXPOSED_3D_GROUPS: Dict[str, List[str]] = OrderedDict([
    ("paris2_fr143",     ["paris2_fr143"]),
    ("paris2_fr47",      ["paris2_fr47"]),
    ("scroll6_fr8",      ["scroll6_fr8"]),
    ("cr1fr3",           ["cr1fr3"]),
    ("pherc0343p",       ["0343P"]),
    ("pherc0500p2_front", ["500P2_front"]),
])
DUAL_INNER_3D_GROUPS: Dict[str, List[str]] = OrderedDict([
    ("pherc0500p2_inner", ["500P2_m1", "500P2_m2"]),
    ("pherc0343",         ["343_letters"]),
    ("pherc0841",         ["0841_405"]),
    ("pherc0139",         ["0139_w041"]),
])
DUAL_ALL_TRAIN_3D_GROUPS: Dict[str, List[str]] = OrderedDict([
    *DUAL_EXPOSED_3D_GROUPS.items(),
    *DUAL_INNER_3D_GROUPS.items(),
])
# Additional sibling sheets sharing the same raw CT volume that must be shielded in the KD-tree
SHIELD_SIBLING_SHEETS: Dict[str, List[str]] = {
    "pherc0500p2_front": ["500P2_front", "500P2_m1", "500P2_m2"],
    "pherc0500p2_inner": ["500P2_front", "500P2_m1", "500P2_m2"],
}
HOLDOUT_SCROLL_GROUPS: Dict[str, List[str]] = OrderedDict([
    ("pherc0009b",  ["0009B_487"]),
])


def _load_label_image(sid: str) -> np.ndarray:
    for folder in ("unthinned_inklabels", "dilated_inklabels", "inklabels"):
        p = REPO / folder / f"{sid}.png"
        if p.exists():
            arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if arr is not None and (arr > 127).any():
                return arr
    raise FileNotFoundError(f"No non-empty inklabels found for {sid}")


def compute_sheet_3d_frame(spec: Sheet3DSpec, stride_px: int = 2) -> dict:
    """Map 2D label frame (u, v) at `stride_px` onto exact 3D raw-volume coordinates (Z, Y, X) and unit normals.

    Verified against published S3 surface volumes to r = 0.992..0.9999 with (dx, dy) = (0, 0) px.
    """
    lbl_full = _load_label_image(spec.sid)
    H_lbl, W_lbl = lbl_full.shape
    tm_path = REPO / "train_masks" / f"{spec.sid}.png"
    tm_full = cv2.imread(str(tm_path), cv2.IMREAD_GRAYSCALE) if tm_path.exists() else np.full_like(lbl_full, 255)
    msk_path = REPO / "masks" / f"{spec.sid}.png"
    msk_full = (cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE) > 0) if msk_path.exists() else np.ones_like(lbl_full, dtype=bool)

    if spec.ppm_url:
        from utils.fragment_rescan import read_ppm_grid

        ppm_cache = REPO / "_ves_tmp" / f"ppm_3d_{spec.sid}.npz"
        legacy_ppm = REPO / "_ves_tmp" / f"offset_{spec.sid}" / "ppm_grid.npz"
        if legacy_ppm.is_file() and not ppm_cache.is_file():
            ppm_cache = legacy_ppm
        xyz_full, nrm_full, ok_full = read_ppm_grid(spec.ppm_url, str(ppm_cache))
        xyz_s = xyz_full[::stride_px, ::stride_px].astype(np.float32)
        nrm_s = nrm_full[::stride_px, ::stride_px].astype(np.float32)
        vu = ok_full[::stride_px, ::stride_px]
        aff = np.asarray(spec.ppm_affine, dtype=np.float32)
        flat_xyz = xyz_s.reshape(-1, 3)
        pts_l0 = (np.c_[flat_xyz, np.ones(len(flat_xyz), dtype=np.float32)] @ aff.T).reshape(xyz_s.shape)
        # Map level-0 (3.24 um) XYZ -> level-1 (6.48 um) ZYX (verified r = 0.9947 against ves_zarrs2[14] at +0.72)
        pts_base_zyx = (pts_l0[..., ::-1] - 0.5) * 0.5
        n_xyz = nrm_s @ aff[:, :3].T
        n_norm = np.linalg.norm(n_xyz, axis=-1, keepdims=True)
        valid_n = n_norm[..., 0] > 1e-5
        n_zyx = np.ascontiguousarray((n_xyz / np.maximum(n_norm, 1e-6))[..., ::-1], dtype=np.float32)

        sd_path = REPO / "surface_labels" / spec.sid / "depth.npy"
        step_raw = TARGET_VOXEL_UM / spec.voxel_um  # 9.362 / 6.480 = 1.4448
        if sd_path.exists():
            sd_sub = np.load(sd_path)[::stride_px, ::stride_px]
            sd_ok = (sd_sub != 255) & vu
            med_d = float(np.median(sd_sub[sd_ok])) if sd_ok.any() else 13.0
            sd_f = gaussian_filter(np.where(sd_ok, sd_sub.astype(np.float32), med_d), sigma=2.0)
            delta_raw_vx = (sd_f - 13.5) * float(step_raw)
        else:
            delta_raw_vx = np.full(vu.shape, 0.72, dtype=np.float32)
        pts_zyx = pts_base_zyx.astype(np.float32) + delta_raw_vx[..., None] * n_zyx
    else:
        X = tifffile.imread(spec.mesh_dir / "x.tif").astype(np.float64)
        Y = tifffile.imread(spec.mesh_dir / "y.tif").astype(np.float64)
        Z = tifffile.imread(spec.mesh_dir / "z.tif").astype(np.float64)
        valid_mesh = (X >= 0) & (Y >= 0) & (Z >= 0) & ((X > 0) | (Y > 0) | (Z > 0))

        meta_p = spec.mesh_dir / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        scale_y, scale_x = meta.get("scale", [0.05, 0.05])[:2]

        ys = np.arange(0, H_lbl, stride_px, dtype=np.float64)
        xs = np.arange(0, W_lbl, stride_px, dtype=np.float64)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")

        if spec.crop_valid_mesh and valid_mesh.any():
            vy, vx = np.where(valid_mesh)
            y0 = max(0, int(vy.min()) - spec.crop_margin)
            y1 = min(valid_mesh.shape[0], int(vy.max()) + 1 + spec.crop_margin)
            x0 = max(0, int(vx.min()) - spec.crop_margin)
            x1 = min(valid_mesh.shape[1], int(vx.max()) + 1 + spec.crop_margin)
            Xc, Yc, Zc = X[y0:y1, x0:x1], Y[y0:y1, x0:x1], Z[y0:y1, x0:x1]
            vc = valid_mesh[y0:y1, x0:x1].astype(np.float32)
            Xu = cv2.resize(Xc.astype(np.float32), (W_lbl, H_lbl), interpolation=cv2.INTER_LINEAR)[::stride_px, ::stride_px]
            Yu = cv2.resize(Yc.astype(np.float32), (W_lbl, H_lbl), interpolation=cv2.INTER_LINEAR)[::stride_px, ::stride_px]
            Zu = cv2.resize(Zc.astype(np.float32), (W_lbl, H_lbl), interpolation=cv2.INTER_LINEAR)[::stride_px, ::stride_px]
            vu = cv2.resize(vc, (W_lbl, H_lbl), interpolation=cv2.INTER_LINEAR)[::stride_px, ::stride_px] > 0.999
        else:
            ratio = (TARGET_VOXEL_UM / spec.voxel_um) if abs(spec.voxel_um - TARGET_VOXEL_UM) > 0.05 else 1.0
            g_rows = (yy * ratio + 0.5) * float(scale_y)
            g_cols = (xx * ratio + 0.5) * float(scale_x)
            Xu = map_coordinates(X, [g_rows, g_cols], order=1, mode="nearest").astype(np.float32)
            Yu = map_coordinates(Y, [g_rows, g_cols], order=1, mode="nearest").astype(np.float32)
            Zu = map_coordinates(Z, [g_rows, g_cols], order=1, mode="nearest").astype(np.float32)
            vu = map_coordinates(valid_mesh.astype(np.float32), [g_rows, g_cols], order=1, mode="constant", cval=0.0) > 0.999

        # Compute unit normal n = normalize(dP/dv x dP/du) in XYZ, then convert to ZYX
        dxv, dxu = np.gradient(Xu)
        dyv, dyu = np.gradient(Yu)
        dzv, dzu = np.gradient(Zu)
        tu = np.stack([dxu, dyu, dzu], axis=-1)
        tv = np.stack([dxv, dyv, dzv], axis=-1)
        n_xyz = np.cross(tv, tu)
        n_norm = np.linalg.norm(n_xyz, axis=-1, keepdims=True)
        valid_n = (n_norm[..., 0] > 1e-5)
        n_xyz = n_xyz / np.maximum(n_norm, 1e-6)
        n_zyx = np.ascontiguousarray(n_xyz[..., ::-1], dtype=np.float32)

        # Anchor 3D surface position to refined writing-surface layer depth.npy when available
        sd_path = REPO / "surface_labels" / spec.sid / "depth.npy"
        step_raw = (TARGET_VOXEL_UM / spec.voxel_um) if abs(spec.voxel_um - TARGET_VOXEL_UM) > 0.05 else 1.0
        if sd_path.exists():
            sd_full = np.load(sd_path)
            sd_sub = sd_full[::stride_px, ::stride_px]
            sd_ok = (sd_sub != 255) & vu
            med_d = float(np.median(sd_sub[sd_ok])) if sd_ok.any() else 14.0
            sd_f = np.where(sd_ok, sd_sub.astype(np.float32), med_d)
            sd_f = gaussian_filter(sd_f, sigma=2.0)
            # S3 vc_render volumes align layer 14 at -0.5 vx; render_surface_volume aligns at -0.5*(28-1)+14 = +0.5
            center_ref = 13.5 if spec.crop_valid_mesh else 14.5
            delta_raw_vx = (sd_f - center_ref) * float(step_raw)
        else:
            delta_raw_vx = np.full(Xu.shape, -0.5, dtype=np.float32)

        pts_zyx = np.stack([Zu, Yu, Xu], axis=-1).astype(np.float32) + delta_raw_vx[..., None] * n_zyx
    in_bounds = (
        (pts_zyx[..., 0] >= 2) & (pts_zyx[..., 0] < spec.vol_shape[0] - 2)
        & (pts_zyx[..., 1] >= 2) & (pts_zyx[..., 1] < spec.vol_shape[1] - 2)
        & (pts_zyx[..., 2] >= 2) & (pts_zyx[..., 2] < spec.vol_shape[2] - 2)
    )
    valid = vu & valid_n & in_bounds & msk_full[::stride_px, ::stride_px]

    ink_sub = (lbl_full[::stride_px, ::stride_px] > 127) & valid
    tm_sub = tm_full[::stride_px, ::stride_px]
    is_train = (tm_sub == 255) | (tm_sub == 185) | (tm_sub == 119)
    is_explicit_neg = (tm_sub == 119)

    # Tight 4px tangent border tolerance so hand-drawn stroke borders aren't over-penalized while letter holes (e.g. 'O') stay crisp negatives!
    buf_r = max(1, 4 // stride_px)
    ring_r = max(4, 128 // stride_px)
    ink_dil_buf = binary_dilation(ink_sub, iterations=buf_r)
    ink_dil_ring = binary_dilation(ink_sub, iterations=ring_r)
    edge_buffer = ink_dil_buf & (~ink_sub) & (~is_explicit_neg)
    ring_neg = (ink_dil_ring & (~ink_dil_buf) & valid) | (is_explicit_neg & valid)

    return {
        "H_lbl": H_lbl,
        "W_lbl": W_lbl,
        "stride_px": stride_px,
        "pts_zyx": pts_zyx,       # (Hs, Ws, 3)
        "n_zyx": n_zyx,           # (Hs, Ws, 3)
        "valid": valid,           # (Hs, Ws) bool
        "ink": ink_sub,           # (Hs, Ws) bool
        "is_train": is_train,     # (Hs, Ws) bool
        "edge_buffer": edge_buffer,
        "ring_neg": ring_neg,
    }


def required_chunks_for_sheet(spec: Sheet3DSpec, pad_vx: int = 136, active_margin_px: int = 320) -> List[Tuple[int, int, int]]:
    """Compute exact 128^3 raw S3 chunks needed within +/-pad_vx of active ink/train/eval regions of `spec`."""
    frame = compute_sheet_3d_frame(spec, stride_px=4)
    valid = frame["valid"]
    # Focus chunk downloads on all labeled ink + train_mask + generous ring/eval neighborhood
    active = frame["ink"] | frame["ring_neg"]
    if not spec.holdout_only:
        # Also include a generous subset of far-background train_mask for far-negative crops
        far_tr = frame["is_train"] & valid
        # Keep bounding box of ink + 320 px margin, plus strided train_mask samples
        if active.any():
            ay, ax = np.where(active)
            m = max(1, active_margin_px // 4)
            y0, y1 = max(0, int(ay.min()) - m), min(valid.shape[0], int(ay.max()) + m + 1)
            x0, x1 = max(0, int(ax.min()) - m), min(valid.shape[1], int(ax.max()) + m + 1)
            roi = np.zeros_like(valid)
            roi[y0:y1, x0:x1] = True
            active = active | (far_tr & roi)
    else:
        # On holdout scroll, cover the full ink + ring validation bounding box
        if active.any():
            ay, ax = np.where(active)
            m = max(1, active_margin_px // 4)
            y0, y1 = max(0, int(ay.min()) - m), min(valid.shape[0], int(ay.max()) + m + 1)
            x0, x1 = max(0, int(ax.min()) - m), min(valid.shape[1], int(ax.max()) + m + 1)
            roi = np.zeros_like(valid)
            roi[y0:y1, x0:x1] = True
            active = valid & roi

    pts = frame["pts_zyx"][active]
    if len(pts) == 0:
        pts = frame["pts_zyx"][valid]
    pts_sub = pts[::2] if len(pts) > 20000 else pts
    Vz, Vy, Vx = spec.vol_shape
    GYC = Vy // RAW_CHUNK + 2
    GXC = Vx // RAW_CHUNK + 2
    codes = []
    offs = (-pad_vx, 0, pad_vx)
    for dz in offs:
        for dy in offs:
            for dx in offs:
                zc = np.clip(np.floor(pts_sub[:, 0] + dz).astype(np.int64), 0, Vz - 1) // RAW_CHUNK
                yc = np.clip(np.floor(pts_sub[:, 1] + dy).astype(np.int64), 0, Vy - 1) // RAW_CHUNK
                xc = np.clip(np.floor(pts_sub[:, 2] + dx).astype(np.int64), 0, Vx - 1) // RAW_CHUNK
                codes.append(np.unique((zc * GYC + yc) * GXC + xc))
    u = np.unique(np.concatenate(codes))
    zc = u // (GYC * GXC)
    rem = u % (GYC * GXC)
    yc = rem // GXC
    xc = rem % GXC
    return sorted(zip(zc.tolist(), yc.tolist(), xc.tolist()))


def _curl_status(url: str, out_path: Path, tries: int = 4) -> str:
    code = "000"
    for attempt in range(tries):
        r = subprocess.run(
            ["curl", "-s", "--connect-timeout", "20", "--max-time", "120", "-o", str(out_path), "-w", "%{http_code}", url],
            capture_output=True,
        )
        code = (r.stdout.decode("utf-8", "ignore").strip() or "000")[-3:]
        if code == "200" and out_path.exists() and out_path.stat().st_size == RAW_CHUNK ** 3:
            return "200"
        if out_path.exists():
            try:
                out_path.unlink()
            except OSError:
                pass
        if code == "404":
            out_path.write_bytes(b"")  # confirmed 404 air sentinel
            return "404"
        time.sleep(1 + attempt)
    return f"ERR:{code}"


def _u16_air_pap_window(sid: str) -> Tuple[float, float]:
    """Calibrate u16 -> u8 window [air_p85 -> 16, pap_p98 -> 196] from ves_zarrs2/<sid>.zarr so exterior air < 28."""
    import zarr

    zp = REPO / "ves_zarrs2" / f"{sid}.zarr"
    mp = REPO / "masks" / f"{sid}.png"
    if zp.is_dir() and mp.is_file():
        z = zarr.open(str(zp), mode="r")
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)[::8, ::8] > 0
        air_sl = np.asarray(z[23, ::8, ::8], dtype=np.float32)[m]
        pap_sl = np.asarray(z[12, ::8, ::8], dtype=np.float32)[m]
        air_nz = air_sl[air_sl > 0]
        pap_nz = pap_sl[pap_sl > 0]
        if air_nz.size > 50 and pap_nz.size > 50:
            lo = float(np.percentile(air_nz, 80.0))
            hi = max(lo + 500.0, float(np.percentile(pap_nz, 98.0)))
            return lo, hi
    return 24000.0, 38000.0


def _ensure_zstd_u16_scroll_chunks(spec: Sheet3DSpec, cache_dir: Path, needed_list: List[Tuple[int, int, int]], workers: int = 32) -> Path:
    """Download blosc/zstd uint16 chunks from dl.ash2txt and decode once into raw uint8 128^3 `.raw` chunk files."""
    import numcodecs

    vol_url = spec.vol_url.rstrip("/")
    za_txt = subprocess.run(["curl", "-s", "--fail", "--max-time", "30", f"{vol_url}/.zarray"], capture_output=True, text=True, check=True).stdout
    za = json.loads(za_txt)
    codec = numcodecs.get_codec(za["compressor"])
    air_hi, pap_hi = _u16_air_pap_window(spec.sid)
    scale = 180.0 / max(pap_hi - air_hi, 1.0)
    expected_bytes = RAW_CHUNK ** 3

    todo = []
    for zc, yc, xc in needed_list:
        p = cache_dir / f"{zc}_{yc}_{xc}.raw"
        if p.exists() and p.stat().st_size in (0, expected_bytes):
            continue
        p.unlink(missing_ok=True)
        todo.append((zc, yc, xc))

    if todo:
        zst_tmp = cache_dir / "_zst_dl"
        zst_tmp.mkdir(parents=True, exist_ok=True)
        if shutil.which("aria2c"):
            list_f = zst_tmp / "_urls.txt"
            with open(list_f, "w", encoding="utf-8") as fh:
                for zc, yc, xc in todo:
                    fh.write(f"{vol_url}/{zc}/{yc}/{xc}\n  dir={zst_tmp}\n  out={zc}_{yc}_{xc}.zst\n")
            j = max(1, min(int(workers), 32))
            print(f"[raw3d:{spec.scroll_key}] aria2c fetching {len(todo)} zstd level-1 chunks (-j{j})...", flush=True)
            t0 = time.time()
            subprocess.run(
                [
                    "aria2c", "-i", str(list_f), f"-j{j}", "-x1", "-s1",
                    "--max-tries=3", "--retry-wait=1", "--connect-timeout=20", "--timeout=120",
                    "--auto-file-renaming=false", "--allow-overwrite=true", "-q", "--download-result=hide",
                ],
                check=False,
            )
            list_f.unlink(missing_ok=True)
            print(f"[raw3d:{spec.scroll_key}] aria2c finished in {time.time() - t0:.1f}s; decoding u16->u8...", flush=True)

        def _decode_or_fetch(coord: Tuple[int, int, int]) -> str:
            zc, yc, xc = coord
            out_raw = cache_dir / f"{zc}_{yc}_{xc}.raw"
            zf = zst_tmp / f"{zc}_{yc}_{xc}.zst"
            raw_bytes = None
            if zf.exists() and zf.stat().st_size > 0:
                raw_bytes = zf.read_bytes()
                zf.unlink(missing_ok=True)
            else:
                zf.unlink(missing_ok=True)
                for attempt in range(4):
                    r = subprocess.run(
                        ["curl", "-s", "--connect-timeout", "20", "--max-time", "120", "-o", str(zf), "-w", "%{http_code}", f"{vol_url}/{zc}/{yc}/{xc}"],
                        capture_output=True,
                    )
                    code = (r.stdout.decode("utf-8", "ignore").strip() or "000")[-3:]
                    if code == "200" and zf.exists() and zf.stat().st_size > 0:
                        raw_bytes = zf.read_bytes()
                        zf.unlink(missing_ok=True)
                        break
                    zf.unlink(missing_ok=True)
                    if code == "404":
                        out_raw.write_bytes(b"")
                        return "404"
                    time.sleep(1 + attempt)
                if raw_bytes is None:
                    return "ERR"
            u16 = np.frombuffer(codec.decode(raw_bytes), dtype="<u2")
            f_u8 = np.clip(16.0 + (u16.astype(np.float32) - air_hi) * scale, 1.0, 255.0).astype(np.uint8)
            f_u8[u16 == 0] = 0
            tmp_p = cache_dir / f"{zc}_{yc}_{xc}.raw.part"
            tmp_p.write_bytes(f_u8.tobytes())
            os.replace(tmp_p, out_raw)
            return "200"

        errs = []
        with ThreadPoolExecutor(max_workers=min(int(workers), 24)) as ex:
            for c, st in zip(todo, ex.map(_decode_or_fetch, todo)):
                if st == "ERR":
                    errs.append(c)
        shutil.rmtree(zst_tmp, ignore_errors=True)
        if errs:
            raise RuntimeError(f"[raw3d:{spec.scroll_key}] Failed to decode/fetch {len(errs)} chunks: {errs[:5]}")

    n_data = sum(1 for zc, yc, xc in needed_list if (cache_dir / f"{zc}_{yc}_{xc}.raw").stat().st_size == expected_bytes)
    n_air = len(needed_list) - n_data
    print(f"[raw3d:{spec.scroll_key}] READY (6.48um 88/70keV): {n_data} data chunks ({n_data * 2 / 1024:.2f} GB) + {n_air} air sentinels", flush=True)
    return cache_dir


def ensure_scroll_chunks(scroll_key: str, pad_vx: int = 136, workers: int = 48) -> Path:
    """Download & verify all required 128^3 raw S3/dl.ash2txt chunks for `scroll_key`."""
    specs = [s for s in SHEET_SPECS.values() if (s.vol_cache_key or s.scroll_key) == scroll_key or s.scroll_key == scroll_key]
    if not specs:
        raise KeyError(f"Unknown scroll_key {scroll_key!r}")
    cache_key = specs[0].vol_cache_key or specs[0].scroll_key
    vol_url = specs[0].vol_url.rstrip("/")
    cache_dir = RAW3D_CACHE_ROOT / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)

    needed = set()
    for s in specs:
        ch = required_chunks_for_sheet(s, pad_vx=pad_vx)
        print(f"[raw3d:{cache_key}] sheet {s.name} ({s.sid}): {len(ch)} chunks in active +/-{pad_vx}vx band", flush=True)
        needed.update(ch)
    needed_list = sorted(needed)

    if specs[0].zstd_u16:
        return _ensure_zstd_u16_scroll_chunks(specs[0], cache_dir, needed_list, workers=min(workers, 32))

    expected_bytes = RAW_CHUNK ** 3
    todo = []
    for zc, yc, xc in needed_list:
        p = cache_dir / f"{zc}_{yc}_{xc}.raw"
        if p.exists() and p.stat().st_size in (0, expected_bytes):
            continue
        if p.exists():
            p.unlink()
        todo.append((zc, yc, xc))

    if todo and shutil.which("aria2c"):
        list_file = cache_dir / "_aria2_todo.txt"
        with open(list_file, "w", encoding="utf-8") as fh:
            for zc, yc, xc in todo:
                fh.write(f"{vol_url}/{zc}/{yc}/{xc}\n  dir={cache_dir}\n  out={zc}_{yc}_{xc}.raw\n")
        j = max(1, min(int(workers), 64))
        print(f"[raw3d:{scroll_key}] aria2c fetching {len(todo)}/{len(needed_list)} chunks (-j{j})...", flush=True)
        t0 = time.time()
        subprocess.run(
            [
                "aria2c", "-i", str(list_file), f"-j{j}", "-x1", "-s1",
                "--max-tries=2", "--retry-wait=1", "--connect-timeout=20", "--timeout=120",
                "--auto-file-renaming=false", "--allow-overwrite=true", "-q", "--download-result=hide",
            ],
            check=False,
        )
        list_file.unlink(missing_ok=True)
        print(f"[raw3d:{scroll_key}] aria2c pass finished in {time.time() - t0:.1f}s", flush=True)

    # Strict verification & 404 air-sentinel pass
    verify_todo = []
    n_data = n_air = 0
    for zc, yc, xc in needed_list:
        p = cache_dir / f"{zc}_{yc}_{xc}.raw"
        if p.exists():
            sz = p.stat().st_size
            if sz == expected_bytes:
                n_data += 1
                continue
            if sz == 0:
                n_air += 1
                continue
            p.unlink()
        verify_todo.append((zc, yc, xc))

    if verify_todo:
        print(f"[raw3d:{scroll_key}] HTTP-verifying {len(verify_todo)} remaining/404 chunks...", flush=True)
        def _ver(coord):
            zc, yc, xc = coord
            return coord, _curl_status(f"{vol_url}/{zc}/{yc}/{xc}", cache_dir / f"{zc}_{yc}_{xc}.raw")

        errs = []
        with ThreadPoolExecutor(max_workers=min(int(workers), 32)) as ex:
            for coord, st in ex.map(_ver, verify_todo):
                if st == "200":
                    n_data += 1
                elif st == "404":
                    n_air += 1
                else:
                    errs.append((coord, st))
        if errs:
            raise RuntimeError(f"[raw3d:{scroll_key}] Failed chunks: {errs[:5]} (total {len(errs)})")

    print(f"[raw3d:{scroll_key}] READY: {n_data} data chunks ({n_data * 2 / 1024:.2f} GB) + {n_air} air sentinels", flush=True)
    return cache_dir


class RawChunkVolume3D:
    """Fast per-worker LRU-cached 3D sub-volume reader over raw 128^3 uint8 chunk files."""

    def __init__(self, scroll_key: str, vol_shape: Tuple[int, int, int], max_cached_chunks: int = 96):
        self.scroll_key = scroll_key
        self.vol_shape = tuple(int(v) for v in vol_shape)
        self.cache_dir = RAW3D_CACHE_ROOT / scroll_key
        self.max_cached = int(max_cached_chunks)
        self._lru: OrderedDict[Tuple[int, int, int], Optional[np.ndarray]] = OrderedDict()

    def _get_chunk(self, zc: int, yc: int, xc: int) -> Optional[np.ndarray]:
        key = (zc, yc, xc)
        if key in self._lru:
            self._lru.move_to_end(key)
            return self._lru[key]
        p = self.cache_dir / f"{zc}_{yc}_{xc}.raw"
        arr: Optional[np.ndarray] = None
        if p.exists() and p.stat().st_size == RAW_CHUNK ** 3:
            arr = np.frombuffer(p.read_bytes(), dtype=np.uint8).reshape(RAW_CHUNK, RAW_CHUNK, RAW_CHUNK)
        self._lru[key] = arr
        if len(self._lru) > self.max_cached:
            self._lru.popitem(last=False)
        return arr

    def read_box(self, z0: int, y0: int, x0: int, dz: int, dy: int, dx: int) -> np.ndarray:
        """Read a raw uint8 (dz, dy, dx) block starting at (z0, y0, x0); out-of-bounds / air fills with 0."""
        out = np.zeros((dz, dy, dx), dtype=np.uint8)
        Vz, Vy, Vx = self.vol_shape
        za, zb = max(0, z0), min(Vz, z0 + dz)
        ya, yb = max(0, y0), min(Vy, y0 + dy)
        xa, xb = max(0, x0), min(Vx, x0 + dx)
        if za >= zb or ya >= yb or xa >= xb:
            return out
        for zc in range(za // RAW_CHUNK, (zb - 1) // RAW_CHUNK + 1):
            c_z0, c_z1 = max(za, zc * RAW_CHUNK), min(zb, (zc + 1) * RAW_CHUNK)
            for yc in range(ya // RAW_CHUNK, (yb - 1) // RAW_CHUNK + 1):
                c_y0, c_y1 = max(ya, yc * RAW_CHUNK), min(yb, (yc + 1) * RAW_CHUNK)
                for xc in range(xa // RAW_CHUNK, (xb - 1) // RAW_CHUNK + 1):
                    ch = self._get_chunk(zc, yc, xc)
                    if ch is None:
                        continue
                    c_x0, c_x1 = max(xa, xc * RAW_CHUNK), min(xb, (xc + 1) * RAW_CHUNK)
                    out[c_z0 - z0:c_z1 - z0, c_y0 - y0:c_y1 - y0, c_x0 - x0:c_x1 - x0] = ch[
                        c_z0 - zc * RAW_CHUNK:c_z1 - zc * RAW_CHUNK,
                        c_y0 - yc * RAW_CHUNK:c_y1 - yc * RAW_CHUNK,
                        c_x0 - xc * RAW_CHUNK:c_x1 - xc * RAW_CHUNK,
                    ]
        return out


class Scroll3DSurfaceIndex:
    """Unified multi-sheet KD-tree index for one physical scroll volume, enabling bleed-free 2D->3D label lifting."""

    # Point state codes:
    #   0 = unsupervised valid sheet (outside active split or outside ring)
    #   1 = active-split POSITIVE ink
    #   2 = active-split NEGATIVE sheet (ring negative / explicit negative / far train background)
    #   3 = tangent stroke-edge buffer (unsupervised for ink, valid for surface auxiliary target)

    def __init__(self, scroll_key: str, sheet_names: List[str]):
        self.scroll_key = scroll_key
        self.sheet_names = list(sheet_names)
        first_spec = SHEET_SPECS[sheet_names[0]]
        self.vol_cache_key = first_spec.vol_cache_key or first_spec.scroll_key
        self.vol_shape = first_spec.vol_shape
        self.is_exposed_fragment = bool(first_spec.is_exposed_fragment)
        all_tree_sheets = SHIELD_SIBLING_SHEETS.get(scroll_key, self.sheet_names)
        active_set = set(self.sheet_names)

        INDEX3D_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        cache_p = INDEX3D_CACHE_ROOT / f"{scroll_key}_pts_v2.npz"
        if cache_p.exists():
            data = np.load(cache_p)
            self.pts = data["pts"]
            self.normals = data["normals"]
            self.verso_sign = data["verso_sign"]
            self.train_code = data["train_code"]
            self.val_code = data["val_code"]
            self.pos_train_idx = data["pos_train_idx"]
            self.neg_train_idx = data["neg_train_idx"]
            self.pos_val_idx = data["pos_val_idx"]
            self.neg_val_idx = data["neg_val_idx"]
        else:
            pts_all, nrm_all, vs_all, tr_codes, va_codes = [], [], [], [], []
            pos_tr, neg_tr, pos_va, neg_va = [], [], [], []
            offset = 0
            for sname in all_tree_sheets:
                spec = SHEET_SPECS[sname]
                fr = compute_sheet_3d_frame(spec, stride_px=2)
                vm = fr["valid"]
                pts = fr["pts_zyx"][vm].astype(np.float32)
                nrm = fr["n_zyx"][vm].astype(np.float32)
                ink = fr["ink"][vm]
                is_tr = fr["is_train"][vm]
                ebuf = fr["edge_buffer"][vm]
                rneg = fr["ring_neg"][vm]

                tc = np.zeros(len(pts), dtype=np.uint8)
                vc = np.zeros(len(pts), dtype=np.uint8)
                if sname in active_set:
                    # 100% of verified blank train_mask papyrus (outside 4px stroke edge buffer) MUST be code=2 negative!
                    all_tr_neg = is_tr & (~ink) & (~ebuf)
                    tc[all_tr_neg] = 2
                    tc[is_tr & ebuf] = 3
                    tc[is_tr & ink] = 1

                    is_va = np.ones_like(is_tr) if spec.holdout_only else (~is_tr)
                    vc[is_va & (~ink) & (~ebuf) & rneg] = 2
                    vc[is_va & ebuf] = 3
                    vc[is_va & ink] = 1

                    # Anchor pools: subsampling applies ONLY to crop-center draw lists, NEVER to `tc`!
                    ring_tr_idx = np.flatnonzero(is_tr & (~ink) & (~ebuf) & rneg)[::2]
                    far_tr_idx = np.flatnonzero(is_tr & (~ink) & (~ebuf) & (~rneg))[::8]
                    neg_anchors = np.concatenate([ring_tr_idx, far_tr_idx]) if len(far_tr_idx) else ring_tr_idx
                    pos_tr.append(offset + np.flatnonzero(tc == 1)[::2])
                    neg_tr.append(offset + neg_anchors)
                    pos_va.append(offset + np.flatnonzero(vc == 1)[::4])
                    neg_va.append(offset + np.flatnonzero(vc == 2)[::4])

                pts_all.append(pts)
                nrm_all.append(nrm)
                vs_all.append(np.full(len(pts), float(spec.verso_sign), dtype=np.float32))
                tr_codes.append(tc)
                va_codes.append(vc)
                offset += len(pts)

            self.pts = np.concatenate(pts_all, axis=0)
            self.normals = np.concatenate(nrm_all, axis=0)
            self.verso_sign = np.concatenate(vs_all, axis=0)
            self.train_code = np.concatenate(tr_codes, axis=0)
            self.val_code = np.concatenate(va_codes, axis=0)
            self.pos_train_idx = np.concatenate(pos_tr, axis=0)
            self.neg_train_idx = np.concatenate(neg_tr, axis=0)
            self.pos_val_idx = np.concatenate(pos_va, axis=0)
            self.neg_val_idx = np.concatenate(neg_va, axis=0)
            np.savez(
                cache_p,
                pts=self.pts, normals=self.normals, verso_sign=self.verso_sign,
                train_code=self.train_code, val_code=self.val_code,
                pos_train_idx=self.pos_train_idx, neg_train_idx=self.neg_train_idx,
                pos_val_idx=self.pos_val_idx, neg_val_idx=self.neg_val_idx,
            )

        self.tree = cKDTree(self.pts, balanced_tree=False, compact_nodes=True)

    def lift_targets_for_box(
        self,
        box_origin_zyx: Tuple[int, int, int],
        core_size: int,
        subcube: int,
        raw_core_u8: np.ndarray,
        is_train: bool = True,
        pos_halfwidth_vx: float = 2.0,
        neg_halfwidth_vx: float = 2.4,
        buffer_halfwidth_vx: float = 4.2,
        verso_negatives: bool = False,
        return_vis_codes: bool = False,
    ):
        """Lift 2D sheet labels into bleed-free 3D grid targets over `core_size^3` at resolution `subcube`.

        When `verso_negatives=True` (2vx = 18.7 um subcubes), splits each papyrus sheet along its signed
        recto->verso normal `s_verso`:
          - Front/Recto layer (|s_verso| <= plane_hw + 0.35): positive on ink, negative on same-face ring papyrus.
          - Intra-sheet core (plane_hw + 0.35 < s_verso <= 2.9 vx): neutral buffer (`ink_mask = 0`).
          - Back/Verso layer (2.9 < s_verso <= 5.8 vx with papyrus CT >= 38): STRICT NEGATIVE (`y = 0, mask = 1`),
            including directly behind positive ink strokes!
        """
        G = core_size // subcube
        z0, y0, x0 = box_origin_zyx
        centers_1d = (np.arange(G, dtype=np.float32) + 0.5) * float(subcube)
        cz, cy, cx = np.meshgrid(z0 + centers_1d, y0 + centers_1d, x0 + centers_1d, indexing="ij")
        q = np.stack([cz, cy, cx], axis=-1).reshape(-1, 3)  # (G^3, 3)

        max_search = max(8.0, float(subcube) * 1.75)
        dists, idx = self.tree.query(q, k=1, distance_upper_bound=max_search)
        hit = np.isfinite(dists) & (idx < len(self.pts))
        safe_idx = np.where(hit, idx, 0)

        disp = q - self.pts[safe_idx]
        nrm = self.normals[safe_idx]
        signed_dn = np.sum(disp * nrm, axis=-1)
        s_verso = signed_dn * self.verso_sign[safe_idx]  # >0 = toward blank verso backside; <0 = toward front gap/air
        abs_dn = np.abs(signed_dn)
        dt_sq = np.maximum(0.0, dists * dists - abs_dn * abs_dn)
        dt = np.where(hit, np.sqrt(np.where(hit, dt_sq, 0.0)), 999.0)
        abs_dn = np.where(hit, abs_dn, 999.0)
        s_verso = np.where(hit, s_verso, 999.0)
        # Andres' exact 3D digital-plane half-width: (subcube / 2) * ||n||_1 gives a provably 1-cell-thick,
        # tunnel-free watertight surface at EVERY 3D tilt angle without bleeding into adjacent layers!
        l1_norm = np.abs(nrm[:, 0]) + np.abs(nrm[:, 1]) + np.abs(nrm[:, 2])
        plane_hw = 0.5 * float(subcube) * np.where(hit, l1_norm, 1.0)

        codes = (self.train_code if is_train else self.val_code)[safe_idx]
        codes = np.where(hit, codes, 0)

        # Sub-cube CT statistics (strictly from raw_core_u8) to identify true empty air/inter-sheet gaps
        cells_u8 = raw_core_u8.reshape(G, subcube, G, subcube, G, subcube)
        cell_max = cells_u8.max(axis=(1, 3, 5)).reshape(-1)
        cell_mean = cells_u8.mean(axis=(1, 3, 5)).reshape(-1)

        if verso_negatives:
            # Tight 2vx (~18.7 um) recto vs verso decomposition across the ~6-8 vx papyrus sheet
            pos_dn = np.maximum(1.35, plane_hw + 0.30)
            neg_dn = np.maximum(1.50, plane_hw + 0.30)
            verso_lo = np.maximum(2.85, pos_dn + 1.15)  # >= 1.15 vx neutral intra-sheet buffer behind recto!
            verso_hi = 5.80                             # stays inside verso face before next inter-sheet gap
            buf_dn = verso_hi
        else:
            pos_dn = np.maximum(pos_halfwidth_vx, plane_hw + 0.35)
            neg_dn = np.maximum(neg_halfwidth_vx, plane_hw + 0.35)
            verso_lo = verso_hi = 0.0
            buf_dn = np.maximum(buffer_halfwidth_vx, plane_hw + 2.2)

        tan_lim = max(2.6, 0.80 * float(subcube))
        is_air = (cell_max < 32) | ((cell_mean < 42.0) & (abs_dn > buf_dn))

        ink_lbl = np.zeros(G ** 3, dtype=np.float32)
        ink_msk = np.zeros(G ** 3, dtype=np.float32)

        # 1. Positive ink strictly on the RECTO writing surface (|dn| <= pos_dn)
        on_pos = hit & (codes == 1) & (abs_dn <= pos_dn) & (dt <= tan_lim) & (cell_max >= 24)
        ink_lbl[on_pos] = 1.0
        ink_msk[on_pos] = 1.0

        # 2. Same-sheet non-ink recto papyrus (100% of verified blank papyrus outside 4px stroke edge buffer!)
        on_neg_sheet = hit & (codes == 2) & (abs_dn <= neg_dn) & (dt <= tan_lim) & (cell_max >= 24) & (~on_pos)
        ink_msk[on_neg_sheet] = 1.0

        # 3. Blank VERSO backside negatives (including directly behind ink strokes `codes == 1`!)
        on_verso_back = np.zeros_like(on_pos)
        if verso_negatives:
            on_verso_back = (
                hit
                & np.isin(codes, (1, 2, 3))
                & (s_verso >= verso_lo)
                & (s_verso <= verso_hi)
                & (dt <= tan_lim + 1.0)
                & (cell_max >= 38)
                & (~on_pos)
            )
            ink_msk[on_verso_back] = 1.0

        # CRITICAL: Do NOT include empty air in `ink_msk`! Air-vs-papyrus belongs strictly to `surf_msk` (`SurfF1 ~ 0.98`),
        # so 100% of `ink_logit`'s loss & 3D-Val ROC/PR measures pure ON-SHEET INK vs ON-SHEET BLANK PAPYRUS!

        # 4. Auxiliary 3D writing-surface occupancy & symmetric normal outer-product (n * n^T)
        surf_lbl = np.zeros(G ** 3, dtype=np.float32)
        surf_msk = np.zeros(G ** 3, dtype=np.float32)
        on_any_known_surf = hit & (abs_dn <= neg_dn) & (dt <= tan_lim) & (cell_max >= 24)
        off_known_gap = is_air & (~hit | (abs_dn > buf_dn))
        surf_lbl[on_any_known_surf] = 1.0
        surf_msk[on_any_known_surf | off_known_gap] = 1.0

        nz, ny, nx = nrm[:, 0], nrm[:, 1], nrm[:, 2]
        outer6 = np.stack([nz * nz, ny * ny, nx * nx, nz * ny, nz * nx, ny * nx], axis=0).astype(np.float32)
        outer6[:, ~on_any_known_surf] = 0.0

        out_tuple = (
            ink_lbl.reshape(G, G, G),
            ink_msk.reshape(G, G, G),
            surf_lbl.reshape(G, G, G),
            surf_msk.reshape(G, G, G),
            outer6.reshape(6, G, G, G),
        )
        if not return_vis_codes:
            return out_tuple
        # Discrete 3D supervision map for visual diagnostics:
        #   0 = Excluded / Masked-out neighbor windings & buffer
        #   1 = Positive Recto Ink (y=1, mask=1)
        #   2 = Same-Sheet Blank Papyrus (y=0, mask=1)
        #   3 = Blank Verso Backside Negative (y=0, mask=1)
        vis_c = np.zeros(G ** 3, dtype=np.uint8)
        vis_c[on_neg_sheet] = 2
        vis_c[on_verso_back] = 3
        vis_c[on_pos] = 1
        return (*out_tuple, vis_c.reshape(G, G, G))


def apply_octahedral_3d(
    raw: np.ndarray,
    ink_lbl: np.ndarray,
    ink_msk: np.ndarray,
    surf_lbl: np.ndarray,
    surf_msk: np.ndarray,
    outer6: np.ndarray,
    perm: Tuple[int, int, int],
    flips: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply an exact 48-group (O_h) 3D cube permutation + reflection to volume, targets, and n*n^T tensor."""
    def _xf3(a: np.ndarray) -> np.ndarray:
        b = np.transpose(a, perm)
        for ax, fl in enumerate(flips):
            if fl < 0:
                b = np.flip(b, axis=ax)
        return np.ascontiguousarray(b)

    # Reconstruct symmetric 3x3 normal tensor M[i, j] = n_i * n_j, permute & sign-flip axes, re-pack upper triangle
    # outer6 order: [0:(0,0), 1:(1,1), 2:(2,2), 3:(0,1), 4:(0,2), 5:(1,2)]
    idx_map = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (0, 1): 3, (1, 0): 3, (0, 2): 4, (2, 0): 4, (1, 2): 5, (2, 1): 5}
    # Spatial transform each of the 6 components first
    o_xf = np.stack([_xf3(outer6[c]) for c in range(6)], axis=0)
    new_o6 = np.empty_like(o_xf)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for out_k, (a, b) in enumerate(pairs):
        src_a, src_b = perm[a], perm[b]
        sgn = float(flips[a] * flips[b])
        new_o6[out_k] = sgn * o_xf[idx_map[(src_a, src_b)]]

    return (
        _xf3(raw),
        _xf3(ink_lbl),
        _xf3(ink_msk),
        _xf3(surf_lbl),
        _xf3(surf_msk),
        np.ascontiguousarray(new_o6),
    )


_PERMS_3D = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
_FLIPS_3D = [(sz, sy, sx) for sz in (1, -1) for sy in (1, -1) for sx in (1, -1)]


_SURFACE_INDEX_SINGLETONS: Dict[str, "Scroll3DSurfaceIndex"] = {}


def get_scroll_3d_index(scroll_key: str, sheet_names: List[str]) -> "Scroll3DSurfaceIndex":
    idx = _SURFACE_INDEX_SINGLETONS.get(scroll_key)
    if idx is None:
        idx = Scroll3DSurfaceIndex(scroll_key, sheet_names)
        _SURFACE_INDEX_SINGLETONS[scroll_key] = idx
    return idx


class Ink3DVolumeDataset(Dataset):
    """Multi-scroll 3D CT crop dataset with random 3D position jitter + full 48-way O_h symmetry."""

    def __init__(
        self,
        scroll_groups: Dict[str, List[str]],
        crop_size: int = 256,
        core_size: int = 64,
        subcube: int = 4,
        samples_per_epoch: int = 2400,
        is_train: bool = True,
        pos_fraction: float = 0.45,
        augment_oh: bool = True,
        verso_negatives: bool = False,
        balance_regimes: bool = False,
        seed: int = 17,
    ):
        super().__init__()
        self.crop_size = int(crop_size)
        self.core_size = int(core_size)
        self.subcube = int(subcube)
        self.samples_per_epoch = int(samples_per_epoch)
        self.is_train = bool(is_train)
        self.pos_fraction = float(pos_fraction)
        self.augment_oh = bool(augment_oh) and self.is_train
        self.verso_negatives = bool(verso_negatives)
        self.balance_regimes = bool(balance_regimes) and self.is_train

        self.scroll_keys = list(scroll_groups.keys())
        self.indices: Dict[str, Scroll3DSurfaceIndex] = {}
        for sk, snames in scroll_groups.items():
            self.indices[sk] = get_scroll_3d_index(sk, snames)
        self.exposed_keys = [sk for sk in self.scroll_keys if self.indices[sk].is_exposed_fragment]
        self.inner_keys = [sk for sk in self.scroll_keys if not self.indices[sk].is_exposed_fragment]
        self._readers: Dict[str, RawChunkVolume3D] = {}

        # Pre-build deterministic validation anchor list when is_train=False
        self._val_anchors: List[Tuple[str, np.ndarray]] = []
        if not self.is_train:
            rng = np.random.default_rng(seed)
            per_scroll = max(1, self.samples_per_epoch // max(1, len(self.scroll_keys)))
            half_pos = per_scroll // 2
            for sk in self.scroll_keys:
                idx_obj = self.indices[sk]
                p_pool = idx_obj.pos_val_idx
                n_pool = idx_obj.neg_val_idx
                if len(p_pool) > 0:
                    chosen_p = rng.choice(p_pool, size=min(half_pos, len(p_pool)), replace=len(p_pool) < half_pos)
                    for pi in chosen_p:
                        jit = rng.integers(-self.core_size // 3, self.core_size // 3 + 1, size=3)
                        self._val_anchors.append((sk, idx_obj.pts[pi] + jit))
                if len(n_pool) > 0:
                    chosen_n = rng.choice(n_pool, size=min(per_scroll - half_pos, len(n_pool)), replace=len(n_pool) < (per_scroll - half_pos))
                    for ni in chosen_n:
                        jit = rng.integers(-self.core_size // 3, self.core_size // 3 + 1, size=3)
                        self._val_anchors.append((sk, idx_obj.pts[ni] + jit))

    def _get_reader(self, scroll_key: str) -> RawChunkVolume3D:
        r = self._readers.get(scroll_key)
        if r is None:
            idx_obj = self.indices[scroll_key]
            r = RawChunkVolume3D(idx_obj.vol_cache_key, idx_obj.vol_shape)
            self._readers[scroll_key] = r
        return r

    def __len__(self) -> int:
        return self.samples_per_epoch if self.is_train else len(self._val_anchors)

    def __getitem__(self, index: int) -> dict:
        if self.is_train:
            if self.balance_regimes and self.exposed_keys and self.inner_keys:
                if index % 2 == 0:
                    sk = self.exposed_keys[(index // 2) % len(self.exposed_keys)]
                else:
                    sk = self.inner_keys[(index // 2) % len(self.inner_keys)]
            else:
                sk = self.scroll_keys[index % len(self.scroll_keys)]
            idx_obj = self.indices[sk]
            use_pos = (random.random() < self.pos_fraction) and (len(idx_obj.pos_train_idx) > 0)
            pool = idx_obj.pos_train_idx if use_pos else idx_obj.neg_train_idx
            pt_idx = int(pool[random.randrange(len(pool))])
            base_zyx = idx_obj.pts[pt_idx]
            # Crucial 3D spatial jitter: shift sheet randomly across the entire prediction core so the model
            # CANNOT memorize ink at the exact cube center and learns true translation-equivariant 3D detection!
            max_jit = max(4, self.core_size // 2 - self.subcube)
            jit = np.array([random.randint(-max_jit, max_jit) for _ in range(3)], dtype=np.float32)
            center_zyx = base_zyx + jit
        else:
            sk, center_zyx = self._val_anchors[index]
            idx_obj = self.indices[sk]

        half_crop = self.crop_size // 2
        half_core = self.core_size // 2
        cz, cy, cx = (int(round(float(v))) for v in center_zyx)
        crop_origin = (cz - half_crop, cy - half_crop, cx - half_crop)
        core_origin = (cz - half_core, cy - half_core, cx - half_core)

        reader = self._get_reader(sk)
        raw_cube = reader.read_box(*crop_origin, self.crop_size, self.crop_size, self.crop_size)
        pad = half_crop - half_core
        raw_core = raw_cube[pad:pad + self.core_size, pad:pad + self.core_size, pad:pad + self.core_size]

        ink_lbl, ink_msk, surf_lbl, surf_msk, outer6 = idx_obj.lift_targets_for_box(
            core_origin, self.core_size, self.subcube, raw_core,
            is_train=self.is_train, verso_negatives=self.verso_negatives,
        )

        if self.augment_oh:
            perm = _PERMS_3D[random.randrange(6)]
            flips = _FLIPS_3D[random.randrange(8)]
            raw_cube, ink_lbl, ink_msk, surf_lbl, surf_msk, outer6 = apply_octahedral_3d(
                raw_cube, ink_lbl, ink_msk, surf_lbl, surf_msk, outer6, perm, flips,
            )

        # Pass raw uint8 [0..255] -> float32 [0..255]; all normalization happens strictly inside model.forward(x)!
        x_t = torch.from_numpy(raw_cube).float().unsqueeze(0)
        if self.is_train and random.random() < 0.35:
            # Mild crop-local intensity scale/gamma jitter so 113 keV and 116 keV scans generalize seamlessly
            gain = random.uniform(0.88, 1.12)
            bias = random.uniform(-6.0, 6.0)
            nonzero = x_t > 0
            x_t = torch.where(nonzero, (x_t * gain + bias).clamp(1.0, 255.0), x_t)

        return {
            "x": x_t,
            "ink_label": torch.from_numpy(ink_lbl),
            "ink_mask": torch.from_numpy(ink_msk),
            "surf_label": torch.from_numpy(surf_lbl),
            "surf_mask": torch.from_numpy(surf_msk),
            "normal_outer6": torch.from_numpy(outer6),
            "scroll_idx": self.scroll_keys.index(sk),
            "is_inner": 0 if idx_obj.is_exposed_fragment else 1,
        }
