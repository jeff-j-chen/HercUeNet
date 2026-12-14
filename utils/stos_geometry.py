"""Render-pixel -> 3D native-voxel geometry of the PHerc0257 sheets (prize sheet and the labelled hx6 tiles), shared by the stos label builder.
All sheets are rendered 1 px = 1 voxel (9.362 um) with STEP px per mesh node, so render pixel (i, j) sits at mesh node (r0 + i / STEP, c0 + j / STEP) (bilinear).
dense_from_nodes returns zyx positions + unit normals of every pixel of a pixel box and a validity mask (all four nodes of the pixel's cell valid)."""
import functools
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np
import tifffile

PRIZE_MESH = REPO / "tifxyz" / "prizesheet_12_3_flatboi"
PRIZE_MASK = REPO / "masks" / "extras" / "prizesheet_12_3_flatboi.png"
HX6 = REPO / "_ves_tmp" / "hx6_0257" / "tifxyz"
TILES = REPO / "output" / "hx6_257_labelled" / "tiles.json"


def _node_fields(x, y, z):
    x, y, z = (np.asarray(a, np.float64) for a in (x, y, z))
    valid = (x > 0) & (y > 0) & (z > 0)
    pos = np.stack([z, y, x], -1)
    pos[~valid] = np.nan
    normal = np.cross(np.gradient(pos, axis=0), np.gradient(pos, axis=1))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    ok = valid & np.isfinite(normal).all(-1)
    return pos, normal, ok


def dense_from_nodes(x, y, z, step: int, node_origin: tuple[float, float], shape: tuple[int, int]):
    """x, y, z: node grids; pixel (i, j) of the output sits at node (node_origin[0] + i / step, node_origin[1] + j / step)."""
    pos, normal, ok = _node_fields(x, y, z)
    h, w = shape
    rows = (node_origin[0] + np.arange(h, dtype=np.float32) / step).astype(np.float32)
    cols = (node_origin[1] + np.arange(w, dtype=np.float32) / step).astype(np.float32)
    map_x, map_y = np.meshgrid(cols, rows)
    weight = cv2.remap(ok.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR)
    out = []
    for array in (pos, normal):
        channels = [cv2.remap(np.where(ok, array[..., k], 0).astype(np.float32), map_x, map_y, cv2.INTER_LINEAR) for k in range(3)]
        out.append(np.stack(channels, -1) / np.maximum(weight, 1e-6)[..., None])
    position, normal = out
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    return position, normal, weight > 0.99


def prize_geometry():
    """exactly assemble_test_segments.render_surface_volume (cv2.resize of the node grids, half-pixel convention, -1 nodes interpolated and dropped by validity > 0.999),
    so a pixel of the prize-sheet render / label is the point returned here."""
    x, y, z = (tifffile.imread(str(PRIZE_MESH / f"{k}.tif")).astype(np.float32) for k in "xyz")
    valid = ((x > 0) & (y > 0) & (z > 0)).astype(np.float32)
    height, width = (x.shape[0] - 1) * 20 + 1, (x.shape[1] - 1) * 20 + 1
    xu, yu, zu = (cv2.resize(a, (width, height), interpolation=cv2.INTER_LINEAR) for a in (x, y, z))
    ok = cv2.resize(valid, (width, height), interpolation=cv2.INTER_LINEAR) > 0.999
    dxv, dxu = np.gradient(xu)
    dyv, dyu = np.gradient(yu)
    dzv, dzu = np.gradient(zu)
    normal = np.cross(np.stack([dxv, dyv, dzv], -1), np.stack([dxu, dyu, dzu], -1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    position = np.stack([zu, yu, xu], -1)
    normal = normal[..., [2, 1, 0]].astype(np.float32)
    return position, normal, ok


@functools.lru_cache(maxsize=None)
def _hx6_grid(key: str):
    return tifffile.imread(str(HX6 / f"{key}.tif"))


def tile_geometry(entry: dict):
    r0, r1, c0, c1 = entry["crop_cells"]
    grids = [_hx6_grid(k)[r0:r1 + 2, c0:c1 + 2] for k in "xyz"]
    return dense_from_nodes(*grids, 16, (0.0, 0.0), tuple(entry["shape"]))


def tiles() -> list[dict]:
    return json.loads(TILES.read_text())
