"""2-column grid (2x2 for four maps) of Studio checkpoints / methods on the prize sheet (prizesheet_12_3_flatboi) at FULL inference resolution (each cell = the render's 3881 x 13661 pixel grid, no text on the cells), a70
(max of 8 CT layers under the unstretched probability at 70%). Titles sit in a strip above each row. Order: row 1 = first two --maps, row 2 = the next two, ...
   python3 utils/grid_prize_steps.py --name x --maps "step 500=a.npy" "step 1000=b.npy" "step 1500=c.npy" "step 2000=d.npy"
Outputs in output/prize_prizesheet_12_3_flatboi/compare/: 2x2_<name>.png, _preview.png, cells_<name>/cell_<i>_a70.png, layout.json"""
import argparse
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np

D = REPO / "output" / "prize_prizesheet_12_3_flatboi"
ALPHA = 0.7
GAP, HEADER = 20, 130
PNG = [cv2.IMWRITE_PNG_COMPRESSION, 3]


def cell(ct, shown, mask):
    gray = np.rint((1 - ALPHA) * ct + ALPHA * shown * 255).astype(np.uint8)
    gray[~mask] = 0
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--maps", nargs="+", required=True, metavar="TITLE=PATH", help="2 columns, as many rows as needed")
    args = ap.parse_args()
    out = D / "compare"
    cells = out / f"cells_{args.name}"
    cells.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(REPO / "masks/extras/prizesheet_12_3_flatboi.png"), cv2.IMREAD_GRAYSCALE) > 0
    height, width = mask.shape
    ct = np.clip(np.asarray(np.load(D / "planes16_front.npy", mmap_mode="r")[4:12]).max(0).astype(np.float32), 0, 200) / 200 * 255
    rows = (len(args.maps) + 1) // 2
    canvas = np.full((rows * (HEADER + height) + (rows - 1) * GAP, 2 * width + GAP, 3), 90, np.uint8)
    layout = {"cell_size_hw": [height, width], "gap": GAP, "header": HEADER, "composite_size_hw": list(canvas.shape[:2]), "cells": {}}
    for index, item in enumerate(args.maps):
        title, path = item.rsplit("=", 1)
        prob = np.load(path).astype(np.float32)
        if prob.shape != mask.shape:
            raise SystemExit(f"{path}: {prob.shape} differs from the sheet {mask.shape}")
        row, col = divmod(index, 2)
        y0, x0 = row * (HEADER + height + GAP), col * (width + GAP)
        image = cell(ct, np.clip(prob, 0, 1), mask)
        cv2.imwrite(str(cells / f"cell_{index + 1}_a70.png"), image, PNG)
        canvas[y0:y0 + HEADER, x0:x0 + width] = 0
        canvas[y0 + HEADER:y0 + HEADER + height, x0:x0 + width] = image
        cv2.putText(canvas, title, (x0 + 20, y0 + HEADER - 35), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 255, 255), 6, cv2.LINE_AA)
        layout["cells"][f"cell_{index + 1}"] = {"x": x0, "y": y0 + HEADER, "title": title, "map": path}
        del image, prob
    cv2.imwrite(str(out / f"2x2_{args.name}.png"), canvas, PNG)
    cv2.imwrite(str(out / f"2x2_{args.name}_preview.png"), cv2.resize(canvas, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA))
    (cells / "layout.json").write_text(json.dumps(layout, indent=1))
    print(f"2x2 {canvas.shape[1]}x{canvas.shape[0]} px, cells {width}x{height}; {out / f'2x2_{args.name}.png'}")


if __name__ == "__main__":
    main()
