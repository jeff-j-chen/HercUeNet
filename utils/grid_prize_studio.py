"""2x2 of the prize sheet (prizesheet_12_3_flatboi) at FULL inference resolution: every cell is exactly the render's pixel grid (3881 x 13661), no resampling, no text on the cells.
  top:    left map overlay        | right map overlay        (8-layer CT max, clipped 0..200, with the UNSTRETCHED map at 70% opacity)
  bottom: left + red label        | right + red label       (the same cells with dilated_inklabels/20261203130000.png in 50% light red)
Default left map = the released Studio base; give --base-prob / --base-title for any other. Titles sit in a strip ABOVE each row, outside the cells.
Outputs in output/prize_prizesheet_12_3_flatboi/compare/: 2x2_<name>.png (composite), 2x2_<name>_preview.png (1/8 scale), and cells_<name>/{left,right}_{a70,a70_red}.png:
four single cells of exactly the render's size (crop and label over these directly) plus layout.json (where each cell sits in the composite).
   python3 utils/grid_prize_studio.py --name x --prob output/.../step_000500_prob.npy --title "Studio step 500" [--base-prob ... --base-title ...]"""
import argparse
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np

D = REPO / "output" / "prize_prizesheet_12_3_flatboi"
RED_BGR, RED_ALPHA, ALPHA = (110, 110, 255), 0.5, 0.7


GAP, HEADER = 20, 130  # px between cells; px of the title strip ABOVE each row (titles never sit on top of a cell)
PNG = [cv2.IMWRITE_PNG_COMPRESSION, 3]


def tint(ct, prob, mask, ink=None):
    """one full-resolution cell: the pixel grid of the inference (height x width of the render), no resampling, no text."""
    gray = np.rint((1 - ALPHA) * ct + ALPHA * np.clip(prob, 0, 1) * 255).astype(np.uint8)
    gray[~mask] = 0
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if ink is not None:
        image[ink] = np.rint((1 - RED_ALPHA) * image[ink] + RED_ALPHA * np.array(RED_BGR)).astype(np.uint8)
    return image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--prob", required=True, help="probability map .npy of the whole prize sheet (right-hand column)")
    ap.add_argument("--title", required=True)
    ap.add_argument("--base-prob", default=None, help="left-hand map (default: the released Studio base, base_prob.npy)")
    ap.add_argument("--base-title", default="Studio base (released)")
    ap.add_argument("--stretch", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="percentiles -> 0/1 for the right map (ALWAYS 60 99 for Reader V4: relative scores)")
    ap.add_argument("--base-stretch", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="the same for the left map")
    ap.add_argument("--flip-label", action="store_true", help="OBSOLETE since 2026-12-07: dilated_inklabels/20261203130000.png is already mirrored (utils/prepare_prize_label.py); do not pass it, it would flip the label back")
    args = ap.parse_args()
    out = D / "compare"
    cells = out / f"cells_{args.name}"
    cells.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(REPO / "masks/extras/prizesheet_12_3_flatboi.png"), cv2.IMREAD_GRAYSCALE) > 0
    ink = cv2.imread(str(REPO / "dilated_inklabels/20261203130000.png"), cv2.IMREAD_GRAYSCALE) >= 128
    if args.flip_label:
        ink = np.ascontiguousarray(ink[:, ::-1])
    maps = {"left": np.load(args.base_prob or D / "base_prob.npy"), "right": np.load(args.prob)}
    height, width = mask.shape
    for name, pct in (("left", args.base_stretch), ("right", args.stretch)):
        if pct is not None:
            low, high = np.percentile(maps[name][mask], pct)
            maps[name] = np.clip((maps[name] - low) / max(float(high - low), 1e-9), 0, 1)
    for name, prob in maps.items():
        if prob.shape != mask.shape:
            raise SystemExit(f"{name} map {prob.shape} differs from the sheet {mask.shape}")
    ct = np.clip(np.asarray(np.load(D / "planes16_front.npy", mmap_mode="r")[4:12]).max(0).astype(np.float32), 0, 200) / 200 * 255
    titles = {"left": args.base_title + (f" (stretched p{args.base_stretch[0]:g}-p{args.base_stretch[1]:g})" if args.base_stretch else ""),
              "right": args.title + (f" (stretched p{args.stretch[0]:g}-p{args.stretch[1]:g})" if args.stretch else "")}
    total_h, total_w = 2 * (HEADER + height) + GAP, 2 * width + GAP
    canvas = np.full((total_h, total_w, 3), 90, np.uint8)
    layout = {"cell_size_hw": [height, width], "gap": GAP, "header": HEADER, "composite_size_hw": [total_h, total_w], "cells": {}}
    for row, (suffix, red) in enumerate((("a70", None), ("a70_red", ink))):
        y0 = row * (HEADER + height + GAP)
        canvas[y0:y0 + HEADER] = 0
        for col, name in enumerate(("left", "right")):
            x0 = col * (width + GAP)
            cell = tint(ct, maps[name], mask, red)
            cv2.imwrite(str(cells / f"{name}_{suffix}.png"), cell, PNG)  # exactly the render's pixel grid: crop and label over it directly
            canvas[y0 + HEADER:y0 + HEADER + height, x0:x0 + width] = cell
            cv2.putText(canvas, titles[name] + (" + label (red)" if red is not None else ""), (x0 + 20, y0 + HEADER - 35), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (0, 255, 255), 6, cv2.LINE_AA)
            layout["cells"][f"{name}_{suffix}"] = {"x": x0, "y": y0 + HEADER, "title": titles[name]}
            del cell
    cv2.imwrite(str(out / f"2x2_{args.name}.png"), canvas, PNG)
    cv2.imwrite(str(out / f"2x2_{args.name}_preview.png"), cv2.resize(canvas, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA))
    (cells / "layout.json").write_text(__import__("json").dumps(layout, indent=1))
    print(f"2x2 {total_w}x{total_h} px (cells {width}x{height}, one per inference pixel); {out / f'2x2_{args.name}.png'}; single cells in {cells}")


if __name__ == "__main__":
    main()
