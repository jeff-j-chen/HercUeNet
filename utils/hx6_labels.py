"""Turn hand-drawn labels of hx6 inference tiles into PHerc0257 training sheets that the Studio trainer reads (finetune_studio.py --corpus mix28_257).

Workflow
  1. draw on output/studio_257_hx6_full/<run>/overlay_a70/<tile>.png (tile = r<row>_c<col>) in your own program: an image of the SAME size as the overlay,
     saved as dilated_inklabels/<tile>.png. 255 = ink; 0 = background; ~127 (anything solid in 48..207) = "unsure": half a letter, a letter you can't read,
     the continuation of a stroke. Unsure pixels are IGNORED by the trainer: neither ink nor background.
     Blank pixels only count as "no ink" within an ellipse around ink / unsure strokes: --negative-radius vertical (default 96 px) and
     --negative-radius-x horizontal (default 48 px, half the vertical expansion), so an undrawn letter further away is never
     punished (--negative-radius 0: the whole crop). Draw 127 over an unlabelled letter that sits right next to a labelled one. Only the region around the
     drawing (+ radius + 128 px of context) is rendered, so labelling one letter costs a small crop. Optional: train_masks/<tile>.png (255 = the region whose
     blank pixels are real negatives, or 119 for hard negatives): it replaces the ring. `ingest --full-tile` keeps the whole tile.
  2. python3 utils/hx6_labels.py status                 which tiles are inferred / labelled / ingested
     python3 utils/hx6_labels.py ingest [tile ...]      no tile: every drawn tile that is new or whose drawing changed
     python3 utils/hx6_labels.py remove <tile> ...      undo an ingest (the drawing in dilated_inklabels/<tile>.png stays)
  3. python3 finetune_studio.py stage --corpus mix28_257, then python3 finetune_studio.py train --corpus mix28_257 --out <name> (add --init <checkpoint> to continue
     from a fine-tune): the ingested tiles are PHerc0257 "target" sheets (weight 4)

What ingest does per tile (alias 20261210<row chunk:2><col block:4> because the trainers key sheets by a numeric id; render ph257_hx6_<tile>)
  - checks the drawing's size against the tile ((r1-r0)*16 x (c1-c0)*16 px, r1/c1 clipped to the sheet) and rejects a mismatch
  - renders the 28-layer uint8 zarr of the crop from the level-0 CT (ves_zarrs2/<render>.zarr), the same planes zarr[5:21] the model saw at inference
  - papyrus mask (masks/extras/<render>.png), exclusion zones around the 257 prize sheets (utils/final_prize_257.py: 30 vx around prizesheet_12_3_flatboi,
    18 vx around the earlier ones; holdout_exclusion_257/<alias>.png, recomputed on every ingest). A drawing entirely inside a zone is skipped without rendering,
    flat depth-13 alias with norm + anchors (assemble_test_segments.make_flat_alias)
  - dilated_inklabels/<alias>.png (255 ink / 127 unsure, inside the sheet), train_masks/<alias>.png, and the row in output/hx6_257_labelled/tiles.json that
    mix6.pherc0257_segments() reads
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np

from utils import final_prize_257

SHEET = REPO / "_ves_tmp" / "hx6_0257" / "tifxyz"
RUNS = REPO / "output" / "studio_257_hx6_full"
MANIFEST = REPO / "output" / "hx6_257_labelled" / "tiles.json"
ROW_CHUNK, BLOCK_COLS, STEP = 330, 128, 16
CROP_MARGIN_PX = 384  # context rendered around the drawing when --negative-radius is 0 (whole crop supervised)
NEGATIVE_RADIUS_PX = 96  # default vertical negative radius around drawn ink / unsure strokes
NEGATIVE_RADIUS_X_PX = 48  # default horizontal negative radius (half the vertical expansion)
MIN_FREE_GB = 100
TILE = re.compile(r"r(\d+)_c(\d+)")


def grid_shape():
    import tifffile

    with tifffile.TiffFile(str(SHEET / "x.tif")) as tif:
        return tif.pages[0].shape


def tile_geometry(name, gh, gw):
    """(r0, r1, c0, c1) in grid cells of a tile name, as studio_257_hx6_full.py cuts them."""
    match = TILE.fullmatch(name)
    if match is None:
        raise ValueError(f"{name}: not a tile name (r<row>_c<col>)")
    r0, c0 = int(match[1]), int(match[2])
    if r0 % ROW_CHUNK or c0 % BLOCK_COLS or r0 >= gh - 1 or c0 >= gw - 1:
        raise ValueError(f"{name}: not a tile of the run (row multiple of {ROW_CHUNK} below {gh - 1}, column multiple of {BLOCK_COLS} below {gw - 1})")
    return r0, min(r0 + ROW_CHUNK, gh - 1), c0, min(c0 + BLOCK_COLS, gw - 1)


def alias_of(name):
    match = TILE.fullmatch(name)
    return f"20261210{int(match[1]) // ROW_CHUNK:02d}{int(match[2]) // BLOCK_COLS:04d}"


def render_of(name):
    return f"ph257_hx6_{name}"


def drawn_tiles():
    return sorted((p.stem for p in (REPO / "dilated_inklabels").glob("r*_c*.png") if TILE.fullmatch(p.stem)), key=lambda n: tuple(map(int, TILE.fullmatch(n).groups())))


def load_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else []


def save_manifest(rows):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.with_suffix(".tmp").write_text(json.dumps(sorted(rows, key=lambda r: r["alias"]), indent=2), encoding="utf-8")
    MANIFEST.with_suffix(".tmp").replace(MANIFEST)


def sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def read_drawing(name, shape):
    """the drawing as drawn: 255 = ink, ~127 = 'unsure / half a letter' (solid strokes of 48..207 are ignored by the trainer, see dataloader.split_extra_labels)."""
    raw = cv2.imread(str(REPO / "dilated_inklabels" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"dilated_inklabels/{name}.png is missing or unreadable")
    if raw.shape != shape:
        raise ValueError(f"{name}: the drawing is {raw.shape[1]}x{raw.shape[0]} px, the tile is {shape[1]}x{shape[0]} px (width x height)")
    return raw


def tile_xyz(grids, r0, r1, c0, c1):
    """float32 [3, H, W] surface coordinates of every pixel of the tile (corner-aligned, as the render samples them)."""
    return final_prize_257.upsample_xyz([g[r0:r1 + 1, c0:c1 + 1] for g in grids[:3]], ((r1 - r0) * STEP + 1, (c1 - c0) * STEP + 1))[:, :-1, :-1]


def write_exclusion(alias, grids, bounds, mask):
    """holdout_exclusion_257/<alias>.png: the prize-sheet zones (utils/final_prize_257.py) over the crop, always recomputed."""
    zone = final_prize_257.exclusion(tile_xyz(grids, *bounds), mask)
    (REPO / "holdout_exclusion_257").mkdir(exist_ok=True)
    cv2.imwrite(str(REPO / "holdout_exclusion_257" / f"{alias}.png"), zone.astype(np.uint8) * 255)
    return zone


def outside_zone_ink(grids, crop, ink, offset):
    """number of drawn ink px of the crop that lie outside the prize-sheet zones, by surface position alone (no render needed)."""
    oy, ox = offset
    zone = final_prize_257.exclusion(tile_xyz(grids, *crop), np.ones(((crop[1] - crop[0]) * STEP, (crop[3] - crop[2]) * STEP), bool))
    return int((ink[oy:oy + zone.shape[0], ox:ox + zone.shape[1]] & ~zone).sum())


def build_render(name, shape, bounds, grids):
    """render zarr + mask + flat alias of a tile (once per crop); returns the papyrus mask and the exclusion zone, which is recomputed every time."""
    import urllib3
    import zarr

    import assemble_test_segments as assembler
    from utils import mix6
    from utils.studio_257_hx6 import render_block

    r0, r1, c0, c1 = bounds
    alias, render = alias_of(name), render_of(name)
    zarr_dir = mix6.zarr_dir()
    mask_path = REPO / "masks" / "extras" / f"{render}.png"
    zarr_path = zarr_dir / f"{render}.zarr"
    if zarr_path.is_dir() and mask_path.is_file() and (zarr_dir / f"{alias}.zarr").exists():
        mask = cv2.imread(str(mask_path), 0) > 0
        if mask.shape == shape and list(zarr.open(str(zarr_path), mode="r").attrs.get("crop", [])) == list(bounds):
            return mask, write_exclusion(alias, grids, bounds, mask)
    shutil.rmtree(zarr_path, ignore_errors=True)  # a different crop of the tile: render again
    free_gb = shutil.disk_usage(REPO).free / 1e9
    if free_gb < MIN_FREE_GB:
        raise SystemExit(f"[abort] only {free_gb:.0f} GB free (< {MIN_FREE_GB} GB)")
    print(f"[ingest] {name}: rendering the 28-layer tile from the CT ...", flush=True)
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    volume = render_block(grids, r0, r1, c0, c1, http, layers=28)
    if volume is None or volume.shape[1:] != shape:
        raise RuntimeError(f"{name}: tile holds no surface or rendered {None if volume is None else volume.shape}")
    mask = (volume[5:21] > 0).any(0)  # the pixels Studio predicts on (predict_studio zeroes the all-zero ones)
    store = zarr.open_array(str(zarr_path), mode="w", shape=volume.shape, chunks=(28, 512, 512), dtype=np.uint8, compressor=None)
    store[:] = volume
    store.attrs.update({"voxel_um": 9.362, "source_voxel_um": 9.362, "sampling": "trilinear", "crop": list(bounds)})
    del volume
    (REPO / "masks" / "extras").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
    link = REPO / "masks" / f"{render}.png"
    if not (link.is_symlink() or link.exists()):
        link.symlink_to(Path("extras") / f"{render}.png")
    status = assembler.make_flat_alias(render, alias, zarr_dir.as_posix())
    if status != "OK":
        raise RuntimeError(f"flat alias {alias}: {status}")
    return mask, write_exclusion(alias, grids, bounds, mask)


def ingest(names, force=False, full_tile=False, radius=NEGATIVE_RADIUS_PX, radius_x=None):
    import tifffile

    from utils.dataloader import split_extra_labels

    rx = (radius // 2 if radius > 0 else 0) if radius_x is None else radius_x
    gh, gw = grid_shape()
    rows = {r["tile"]: r for r in load_manifest()}
    todo = []
    for name in names:
        bounds = tile_geometry(name, gh, gw)
        label_file = REPO / "dilated_inklabels" / f"{name}.png"
        if not label_file.is_file():
            print(f"[ingest] {name}: no drawing at dilated_inklabels/{name}.png, skipped")
            continue
        split_path = REPO / "train_masks" / f"{name}.png"
        stamp = sha1(label_file) + (sha1(split_path) if split_path.is_file() else "") + f"|F{int(full_tile)}R{radius}X{rx}|" + final_prize_257.stamp()
        if not force and rows.get(name, {}).get("stamp") == stamp:
            print(f"[ingest] {name}: up to date")
            continue
        todo.append((name, bounds, stamp))
    if not todo:
        return
    grids = [tifffile.imread(str(SHEET / f"{k}.tif")) for k in ("x", "y", "z", "nx", "ny", "nz")]
    for name, (r0, r1, c0, c1), stamp in todo:
        tile_shape = ((r1 - r0) * STEP, (c1 - c0) * STEP)
        split_file = REPO / "train_masks" / f"{name}.png"
        try:
            drawing = read_drawing(name, tile_shape)
            ink, unsure = split_extra_labels(drawing)
            split = None
            if split_file.is_file():
                split = cv2.imread(str(split_file), cv2.IMREAD_GRAYSCALE)
                if split is None or split.shape != tile_shape:
                    raise ValueError(f"train_masks/{name}.png must be {tile_shape[1]}x{tile_shape[0]} px")
                split = (split >= 240) | ((split >= 100) & (split <= 143))  # the trainer's own rule: a train region (255) or a hard-negative one (119)
            focus = ink | unsure
            if not ink.any():
                raise ValueError("the drawing has no ink (255)")
            margin = CROP_MARGIN_PX if radius <= 0 else radius + 128
            if split is not None:
                focus = focus | split
            if full_tile:
                crop = (r0, r1, c0, c1)
            else:
                # only the region around the drawing is rendered: ink / unsure / train-region bounding box + context, on whole grid cells
                ys, xs = np.flatnonzero(focus.any(1)).tolist(), np.flatnonzero(focus.any(0)).tolist()
                top, bottom = max(0, ys[0] - margin), min(tile_shape[0], ys[-1] + 1 + margin)
                left, right = max(0, xs[0] - margin), min(tile_shape[1], xs[-1] + 1 + margin)
                crop = (r0 + top // STEP, r0 + -(-bottom // STEP), c0 + left // STEP, c0 + -(-right // STEP))
            shape = ((crop[1] - crop[0]) * STEP, (crop[3] - crop[2]) * STEP)
            oy, ox = (crop[0] - r0) * STEP, (crop[2] - c0) * STEP
            window = (slice(oy, oy + shape[0]), slice(ox, ox + shape[1]))
            if outside_zone_ink(grids, crop, ink[window], (0, 0)) < 20:
                # everything drawn is inside the held-out zone: render nothing, drop whatever an earlier ingest left
                print(f"[ingest] {name}: every drawn ink px lies within the prize-sheet exclusion zone, skipped (nothing is rendered or trained)", flush=True)
                if name in rows:
                    remove([name])
                    rows.pop(name, None)
                continue
            ink, unsure = ink[window], unsure[window]
            split = None if split is None else split[window]
            mask, exclusion = build_render(name, shape, crop, grids)
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            print(f"[ingest] {name}: FAILED, {error}", flush=True)
            continue
        alias = alias_of(name)
        ink, unsure = ink & mask, unsure & mask & ~ink
        kept = int((ink & ~exclusion).sum())
        if kept < 20:
            print(f"[ingest] {name}: only {kept} ink px remain inside the sheet and outside the prize-sheet exclusion, not added to the corpus", flush=True)
            if name in rows:
                remove([name])
                rows.pop(name, None)
            continue
        # which pixels may count as "no ink": the train region you drew, else an ellipse (rx horizontal, radius vertical) around ink & unsure strokes, else (radius 0) the whole crop
        if split is not None:
            region = mask & split
        elif radius > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(0, rx) + 1, 2 * radius + 1))
            region = mask & (cv2.dilate((ink | unsure).astype(np.uint8), kernel) > 0)
        else:
            region = mask
        # unsure strokes stay at 127: the trainer drops them from the supervised pixels (neither ink nor background)
        label = np.where(ink, 255, np.where(unsure, 127, 0)).astype(np.uint8)
        cv2.imwrite(str(REPO / "dilated_inklabels" / f"{alias}.png"), label)
        cv2.imwrite(str(REPO / "train_masks" / f"{alias}.png"), region.astype(np.uint8) * 255)
        supervised = int((region & ~exclusion & ~unsure).sum())
        rows[name] = {"tile": name, "alias": alias, "render": render_of(name), "crop_cells": list(crop), "tile_offset_px": [oy, ox], "shape": list(shape),
                      "ink_px": int(ink.sum()), "unsure_px": int(unsure.sum()), "ink_px_trained": kept, "excluded_px": int(exclusion.sum()),
                      "supervised_px": supervised, "negative_radius_px": radius, "negative_radius_x_px": rx, "stamp": stamp}
        save_manifest(list(rows.values()))
        print(f"[ingest] {name} -> alias {alias}: crop {shape[1]}x{shape[0]} px of the {tile_shape[1]}x{tile_shape[0]} tile at (y {oy}, x {ox}), ink {int(ink.sum())} px "
              f"({kept} outside the exclusion), unsure {int(unsure.sum())} px (ignored), supervised {supervised} px, excluded {int(exclusion.sum())} px", flush=True)


def remove(names):
    rows = {r["tile"]: r for r in load_manifest()}
    for name in names:
        alias, render = alias_of(name), render_of(name)
        from utils import mix6

        zarr_dir = mix6.zarr_dir()
        for path in (zarr_dir / f"{alias}.zarr", zarr_dir / f"{render}.zarr", REPO / "masks" / f"{alias}.png", REPO / "masks" / f"{render}.png",
                     REPO / "masks" / "extras" / f"{render}.png", REPO / "dilated_inklabels" / f"{alias}.png", REPO / "train_masks" / f"{alias}.png",
                     REPO / "holdout_exclusion_257" / f"{alias}.png", REPO / "surface_labels" / alias, REPO / "_ves_tmp" / "studio_data" / alias):
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
        import assemble_test_segments as assembler

        for cache in ("norm_cache.json", "surface_anchor_cache.json"):
            for key in (alias, render):
                assembler._drop_json_key(str(REPO / "utils" / cache), key)
        rows.pop(name, None)
        print(f"[remove] {name} (alias {alias})")
    save_manifest(list(rows.values()))


def status():
    rows = {r["tile"]: r for r in load_manifest()}
    inferred = {}
    for run in sorted(RUNS.glob("*/overlay_a*")):
        for tile in run.glob("r*_c*.png"):
            inferred.setdefault(tile.stem, tile)
    print(f"{len(inferred)} tiles inferred, {len(drawn_tiles())} drawn, {len(rows)} ingested ({sum(r['ink_px_trained'] for r in rows.values())} ink px)")
    for name in sorted(set(drawn_tiles()) | set(rows)):
        label_file = REPO / "dilated_inklabels" / f"{name}.png"
        state = "ingested" if name in rows else "drawn, not ingested"
        if name in rows and label_file.is_file():
            current = sha1(label_file) + (sha1(REPO / "train_masks" / f"{name}.png") if (REPO / "train_masks" / f"{name}.png").is_file() else "")
            state = "ingested" if current == rows[name]["stamp"].split("|")[0] else "ingested, drawing changed since"
        print(f"  {name:<16} {'inferred' if name in inferred else 'NOT inferred':<13} {state}" + (f"  alias {rows[name]['alias']}" if name in rows else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    ing = sub.add_parser("ingest")
    ing.add_argument("tiles", nargs="*")
    ing.add_argument("--force", action="store_true", help="redo even when the drawing is unchanged")
    ing.add_argument("--negative-radius", type=int, default=NEGATIVE_RADIUS_PX,
                     help="vertical px around ink/unsure strokes whose blank pixels are trained as no ink (default %(default)s; 0 = whole crop)")
    ing.add_argument("--negative-radius-x", type=int, default=None,
                     help="horizontal px around ink/unsure strokes (default: half of --negative-radius, i.e. 48 px)")
    ing.add_argument("--full-tile", action="store_true", help="render and supervise the whole tile instead of the region around the drawing")
    rem = sub.add_parser("remove")
    rem.add_argument("tiles", nargs="+")
    args = ap.parse_args()
    if args.command == "status":
        status()
    elif args.command == "ingest":
        ingest([Path(t).stem for t in args.tiles] or drawn_tiles(), args.force, args.full_tile, args.negative_radius, args.negative_radius_x)
    else:
        remove([Path(t).stem for t in args.tiles])


if __name__ == "__main__":
    main()
