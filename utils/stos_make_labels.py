"""Build the stos 3D scribble-label parquet for PHerc0257 from the 2D labels we already use (the staged Studio sheets): the current prize sheet drawing + the 19 labelled hx6 tiles.
Every labelled render pixel becomes a 3D point on the mesh (utils/stos_geometry.py: the render's own pixel -> voxel mapping, native 9.362 um voxel coordinates):
  ink       pixels of ink.npy, on a --ink-stride lattice, at --ink-offsets voxels along the surface normal (default -1 0 1: the ink layer is ~2-3 voxels thick at 9 um)
  no_ink    supervised background (mask.npy) farther than --guard px from any ink (the drawn edge is only good to a few px), offset 0, on a lattice of --near-stride
            within --near-radius px of ink and --far-stride beyond it
Scribbles (the unit stos weights by) are 32 x 32 px blocks of one class of one sheet, so a long stroke is many scribbles and the loss is not dominated by one of them.
--holdout-left F blanks the left F of the prize sheet (labels AND supervision) so it can be scored; the 19 tiles are always used in full.
   python3 utils/stos_make_labels.py --out _ves_tmp/stos/labels_257_holdout.parquet --holdout-left 0.25
   python3 utils/stos_make_labels.py --out _ves_tmp/stos/labels_257_full.parquet"""
import argparse
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from utils import stos_geometry as geometry

STAGED = REPO / "_ves_tmp" / "studio_data"
PRIZE_ALIAS = "20261203130000"
BLOCK = 32


def lattice(mask: np.ndarray, stride: int) -> np.ndarray:
    keep = np.zeros_like(mask)
    keep[::stride, ::stride] = True
    return mask & keep


def sheet_classes(alias: str, holdout_left: float, args):
    ink = np.load(STAGED / alias / "ink.npy") > 0
    sup = np.load(STAGED / alias / "mask.npy") > 0
    if alias == PRIZE_ALIAS and holdout_left > 0:
        cut = int(ink.shape[1] * holdout_left)
        ink[:, :cut] = False
        sup[:, :cut] = False
    ink_u8 = ink.astype(np.uint8)
    near_guard = cv2.dilate(ink_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.guard + 1,) * 2)) > 0
    ring = cv2.dilate(ink_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.near_radius + 1,) * 2)) > 0
    background = sup & ~near_guard
    return {
        "ink": lattice(ink, args.ink_stride),
        "no_ink_near": lattice(background & ring, args.near_stride),
        "no_ink_far": lattice(background & ~ring, args.far_stride),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout-left", type=float, default=0.0)
    ap.add_argument("--ink-stride", type=int, default=2)
    ap.add_argument("--near-stride", type=int, default=3)
    ap.add_argument("--far-stride", type=int, default=9)
    ap.add_argument("--near-radius", type=int, default=96)
    ap.add_argument("--guard", type=int, default=6)
    ap.add_argument("--ink-offsets", type=float, nargs="+", default=[-1.0, 0.0, 1.0])
    ap.add_argument("--no-ink-offsets", type=float, nargs="+", default=[0.0])
    args = ap.parse_args()

    sheets = [(PRIZE_ALIAS, geometry.prize_geometry)] + [(t["alias"], (lambda e=t: geometry.tile_geometry(e))) for t in geometry.tiles()]
    rows = {"scroll": [], "scribble_id": [], "label": [], "grown": [], "parent_id": []}
    point_chunks: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for alias, geo in sheets:
        classes = sheet_classes(alias, args.holdout_left, args)
        if not any(m.any() for m in classes.values()):
            continue
        position, normal, valid = geo()
        shape = valid.shape
        for cls, mask in classes.items():
            mask = mask & valid
            ii, jj = np.nonzero(mask)
            if len(ii) == 0:
                continue
            label = "ink" if cls == "ink" else "no_ink"
            offsets = args.ink_offsets if cls == "ink" else args.no_ink_offsets
            block = (ii // BLOCK) * (shape[1] // BLOCK + 1) + (jj // BLOCK)
            order = np.argsort(block, kind="stable")
            ii, jj, block = ii[order], jj[order], block[order]
            splits = np.flatnonzero(np.diff(block)) + 1
            for part_i, part_j, part_b in zip(np.split(ii, splits), np.split(jj, splits), np.split(block, splits)):
                base, direction = position[part_i, part_j], normal[part_i, part_j]
                pts = np.concatenate([base + o * direction for o in offsets]).astype(np.float32)
                rows["scroll"].append("PHerc0257")
                rows["scribble_id"].append(f"{alias}:{cls}:{int(part_b[0])}")
                rows["label"].append(label)
                rows["grown"].append(False)
                rows["parent_id"].append(None)
                point_chunks.append(pts)
            counts[f"{alias}:{label}"] = counts.get(f"{alias}:{label}", 0) + int(mask.sum())
        print(f"[labels] {alias}: " + ", ".join(f"{k} {int(v.sum())} px" for k, v in classes.items()), flush=True)
        del position, normal, valid

    lengths = np.array([len(p) for p in point_chunks])
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    flat = np.concatenate(point_chunks).astype(np.float32)
    triples = pa.FixedSizeListArray.from_arrays(pa.array(flat.ravel(), pa.float32()), 3)
    points = pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), triples)
    table = pa.table({
        "scroll": rows["scroll"], "scribble_id": rows["scribble_id"], "label": rows["label"], "grown": rows["grown"], "parent_id": pa.array(rows["parent_id"], pa.string()),
        "points_zyx": points,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out)
    labels = np.array(rows["label"])
    summary = {"scribbles": int(len(labels)), "ink_scribbles": int((labels == "ink").sum()), "points": int(len(flat)), "ink_points": int(lengths[labels == "ink"].sum()),
               "no_ink_points": int(lengths[labels == "no_ink"].sum()), "holdout_left": args.holdout_left, "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
