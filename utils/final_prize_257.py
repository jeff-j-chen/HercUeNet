"""The held-out PHerc0257 prize-sheet zones: nothing within 20 voxels of prizesheet_12_14_trfix_bot_ext_flatboi_kit may be trained on.

  prizesheet_12_14_trfix_bot_ext_flatboi_kit   20.0 vx (+ 1.25 vx render sampling slack + 5 px safety dilation)

Computes exclusion masks (holdout_exclusion_257/<alias>.png) for every 257 training sheet:
  - the 19 labelled PHerc0257 HerculeX tiles (aliases 20261210*, using cropped tile meshes or full hx6_0257 mesh)
  - prizesheet_12_13 (both holdout_exclusion_257/prizesheet_12_13.png and holdout_exclusion_257/20261213130000.png)

  python3 -m utils.final_prize_257 build [--force]
"""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np

FINAL_MESH = "prizesheet_12_14_trfix_bot_ext_flatboi_kit"
RADIUS_VOX = 20.0
ZONES = ((FINAL_MESH, RADIUS_VOX),)
RENDER_SLACK_VX = 1.25
DENSIFY = 8
EXCLUSION_DIR = REPO / "holdout_exclusion_257"
FIGURE_DIR = REPO / "output" / "holdout_exclusion_257"


def stamp() -> str:
    """changes when the prize mesh is replaced so ingest/staging recompute exclusions."""
    return "|".join(
        f"{mesh}:{radius}:{(REPO / 'tifxyz' / mesh / 'x.tif').stat().st_mtime_ns if (REPO / 'tifxyz' / mesh / 'x.tif').is_file() else 0}"
        for mesh, radius in ZONES
    )


@functools.lru_cache(maxsize=None)
def _trees(key: str):
    import tifffile
    from scipy.spatial import cKDTree

    trees = []
    for mesh, radius in ZONES:
        folder = REPO / "tifxyz" / mesh
        if not (folder / "x.tif").is_file():
            if mesh == FINAL_MESH:
                raise FileNotFoundError(f"the current prize sheet tifxyz/{mesh} is missing: refusing to build exclusions without it")
            continue
        x, y, z = (tifffile.imread(str(folder / f"{k}.tif")).astype(np.float64) for k in "xyz")
        valid = ((x > 0) & (y > 0) & (z > 0)).astype(np.float32)
        height, width = (x.shape[0] - 1) * DENSIFY + 1, (x.shape[1] - 1) * DENSIFY + 1
        dense = [cv2.resize(a, (width, height), interpolation=cv2.INTER_LINEAR) for a in (x, y, z)]
        ok = cv2.resize(valid, (width, height), interpolation=cv2.INTER_LINEAR) > 0.99
        points = np.stack([a[ok] for a in dense], axis=-1)
        if len(points):
            trees.append((points.min(0), points.max(0), cKDTree(points), radius + RENDER_SLACK_VX))
    return trees


def excluded_points(points: np.ndarray) -> np.ndarray:
    """bool [N]: which (x, y, z) surface points lie within 20 voxels (+ slack) of the prize mesh."""
    out = np.zeros(len(points), bool)
    for low, high, tree, radius in _trees(stamp()):
        near = np.flatnonzero(((points >= low - radius - 1) & (points <= high + radius + 1)).all(1))
        if len(near):
            distance, _ = tree.query(points[near], distance_upper_bound=radius + 1.0, workers=-1)
            out[near[distance <= radius]] = True
    return out


def exclusion(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """bool [H, W] zone of a sheet whose pixels have surface coordinates xyz [3, H, W]."""
    zone = np.zeros(valid.shape, bool)
    if valid.any():
        zone[valid] = excluded_points(xyz[:, valid].T)
    if zone.any():
        zone = cv2.dilate(zone.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return zone


def upsample_xyz(grids_xyz, size) -> np.ndarray:
    """float32 [3, H, W] surface coordinates of a sheet from its (x, y, z) grids, corner-aligned bilinear."""
    import torch
    import torch.nn.functional as F

    block = np.stack([np.asarray(g, np.float32) for g in grids_xyz])
    return F.interpolate(torch.from_numpy(block)[None], size=(int(size[0]), int(size[1])), mode="bilinear", align_corners=True)[0].numpy()


def _load_mask(name: str) -> np.ndarray | None:
    for p in (REPO / "masks" / f"{name}.png", REPO / "masks" / "extras" / f"{name}.png"):
        if p.is_file():
            return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0
    return None


def _tile_xyz_for_row(row: dict) -> np.ndarray:
    import tifffile

    cropped_dir = REPO / "tifxyz" / "hx6_257_tiles" / row["tile"]
    if (cropped_dir / "x.tif").is_file():
        grids = [tifffile.imread(str(cropped_dir / f"{k}.tif")) for k in "xyz"]
    else:
        full_dir = REPO / "_ves_tmp" / "hx6_0257" / "tifxyz"
        r0, r1, c0, c1 = row["crop_cells"]
        grids = [tifffile.imread(str(full_dir / f"{k}.tif"))[r0:r1 + 1, c0:c1 + 1] for k in "xyz"]
    h, w = row["shape"]
    return upsample_xyz(grids, (h + 1, w + 1))[:, :-1, :-1]


def build_all(force: bool = False) -> dict:
    """Build 20-voxel exclusion masks against prizesheet_12_14_trfix_bot_ext_flatboi_kit for all 257 training sheets (hx6 tiles + prizesheet_12_13)."""
    import tifffile

    EXCLUSION_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = EXCLUSION_DIR / "summary.json"
    wanted_stamp = stamp()
    if not force and summary_path.is_file():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        if old.get("stamp") == wanted_stamp and old.get("holdout") == FINAL_MESH and old.get("radius_vox") == RADIUS_VOX:
            if (EXCLUSION_DIR / "prizesheet_12_13.png").is_file() and (EXCLUSION_DIR / "20261213130000.png").is_file():
                print(f"[exclusion_257] up to date for {FINAL_MESH} (r={RADIUS_VOX} vx)", flush=True)
                return old

    summary = {"holdout": FINAL_MESH, "radius_vox": RADIUS_VOX, "stamp": wanted_stamp, "sheets": {}}
    pixel_cm2 = (9.362e-4) ** 2

    # 1. prizesheet_12_13 (train target)
    mesh13 = REPO / "tifxyz" / "prizesheet_12_13"
    mask13 = _load_mask("prizesheet_12_13")
    if (mesh13 / "x.tif").is_file() and mask13 is not None:
        grids13 = [tifffile.imread(str(mesh13 / f"{k}.tif")) for k in "xyz"]
        h, w = mask13.shape
        xyz13 = upsample_xyz(grids13, ((grids13[0].shape[0] - 1) * 20 + 1, (grids13[0].shape[1] - 1) * 20 + 1))[:, :h, :w]
        zone13 = exclusion(xyz13, mask13)
        u8 = zone13.astype(np.uint8) * 255
        cv2.imwrite(str(EXCLUSION_DIR / "prizesheet_12_13.png"), u8)
        cv2.imwrite(str(EXCLUSION_DIR / "20261213130000.png"), u8)
        kept = int((mask13 & ~zone13).sum())
        disc = int((mask13 & zone13).sum())
        tot = int(mask13.sum())
        summary["sheets"]["prizesheet_12_13"] = {
            "alias": "20261213130000", "papyrus_cm2": round(tot * pixel_cm2, 3),
            "discarded_cm2": round(disc * pixel_cm2, 3), "kept_cm2": round(kept * pixel_cm2, 3),
            "discarded_fraction": round(disc / max(tot, 1), 4),
        }
        vis = np.full((h, w, 3), 255, dtype=np.uint8)
        vis[mask13] = (205, 205, 205)
        vis[mask13 & zone13] = (240, 110, 110)
        vis_small = cv2.resize(vis, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(FIGURE_DIR / "prizesheet_12_13_excl.png"), vis_small)
        print(f"[exclusion_257] prizesheet_12_13: discarded {disc:,}/{tot:,} px ({100*disc/max(tot,1):.1f}%), kept {kept:,} px", flush=True)

    # 2. All labelled hx6 tiles
    tiles_json = REPO / "output" / "hx6_257_labelled" / "tiles.json"
    if tiles_json.is_file():
        rows = json.loads(tiles_json.read_text(encoding="utf-8"))
        for row in rows:
            alias = str(row["alias"])
            mask = _load_mask(alias)
            if mask is None:
                continue
            xyz = _tile_xyz_for_row(row)
            zone = exclusion(xyz, mask)
            cv2.imwrite(str(EXCLUSION_DIR / f"{alias}.png"), zone.astype(np.uint8) * 255)
            disc = int((mask & zone).sum())
            tot = int(mask.sum())
            summary["sheets"][alias] = {
                "tile": row["tile"], "papyrus_cm2": round(tot * pixel_cm2, 3),
                "discarded_cm2": round(disc * pixel_cm2, 3), "discarded_fraction": round(disc / max(tot, 1), 4),
            }
            print(f"[exclusion_257] {row['tile']} ({alias}): discarded {disc:,}/{tot:,} px ({100*disc/max(tot,1):.1f}%)", flush=True)

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_all(force="--force" in sys.argv[2:])
    else:
        print(__doc__)
