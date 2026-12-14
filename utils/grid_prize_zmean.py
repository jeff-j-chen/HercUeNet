"""2x2 of the prize sheet (prizesheet_12_3_flatboi) at FULL inference resolution (every cell = the render's 3881 x 13661 pixel grid, no resampling, no text on the cells), all at a70:
  studio base                | reader-v4 base (stretched p60-p99)
  studio finetune            | z-score mean of studio base and reader-v4 base
Reader V4's output is a relative score, not a probability: EVERY reader-v4 map is shown stretched from its p60 -> 0 to p99 -> 1 over the papyrus (READER_STRETCH). Studio maps are
shown as their unstretched probability. The z-score panel averages the z-scored stretched maps: studio p1-p99.5, reader-v4 p60-p99 (then shown from its own p1 to p99.5).
Titles are in a strip ABOVE each row, outside the cells. Outputs in output/prize_prizesheet_12_3_flatboi/compare/:
  2x2_<name>.png (composite), 2x2_<name>_preview.png (1/8 scale), cells_<name>/{studio_base,reader_base,studio_finetune,zscore_base}_a70.png (single full-resolution cells) + layout.json
   python3 utils/grid_prize_zmean.py --name x [--studio-ft output/.../step_000500_prob.npy --ft-title "Studio retrained step 500"]"""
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
READER_STRETCH = (60.0, 99.0)  # percentiles -> 0 / 1 for every Reader V4 map (relative scores)
STUDIO_STRETCH = (1.0, 99.5)  # only used for the z-score input


def stretch(prob, mask, low_high):
    low, high = np.percentile(prob[mask], low_high)
    return np.clip((prob - low) / max(float(high - low), 1e-9), 0, 1)


def cell(ct, shown, mask):
    gray = np.rint((1 - ALPHA) * ct + ALPHA * shown * 255).astype(np.uint8)
    gray[~mask] = 0
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--studio-base", default=str(D / "base_prob.npy"))
    ap.add_argument("--reader-base", default=str(D / "readerv4_released" / "prob.npy"))
    ap.add_argument("--studio-ft", default=str(D / "only257_fixed_s500" / "step_000500_prob.npy"))
    ap.add_argument("--ft-title", default="Studio finetune (retrained, step 500)")
    args = ap.parse_args()
    out = D / "compare"
    cells = out / f"cells_{args.name}"
    cells.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(REPO / "masks/extras/prizesheet_12_3_flatboi.png"), cv2.IMREAD_GRAYSCALE) > 0
    height, width = mask.shape
    maps = {key: np.load(path).astype(np.float32) for key, path in (("studio_base", args.studio_base), ("reader_base", args.reader_base), ("studio_finetune", args.studio_ft))}
    for key, prob in maps.items():
        if prob.shape != mask.shape:
            raise SystemExit(f"{key} map {prob.shape} differs from the sheet {mask.shape}")
    ct = np.clip(np.asarray(np.load(D / "planes16_front.npy", mmap_mode="r")[4:12]).max(0).astype(np.float32), 0, 200) / 200 * 255

    reader = stretch(maps["reader_base"], mask, READER_STRETCH)
    studio_z = stretch(maps["studio_base"], mask, STUDIO_STRETCH)
    z = np.mean([(m - m[mask].mean()) / max(float(m[mask].std()), 1e-6) for m in (studio_z, reader)], axis=0)
    zscore = stretch(z.astype(np.float32), mask, (1.0, 99.5))
    del z, studio_z
    panels = [
        ("studio_base", "Studio base (released)", np.clip(maps["studio_base"], 0, 1)),
        ("reader_base", "Reader V4 base (released), stretched p60-p99", reader),
        ("studio_finetune", args.ft_title, np.clip(maps["studio_finetune"], 0, 1)),
        ("zscore_base", "z-score mean: Studio base (p1-p99.5) + Reader V4 base (p60-p99)", zscore),
    ]
    canvas = np.full((2 * (HEADER + height) + GAP, 2 * width + GAP, 3), 90, np.uint8)
    layout = {"cell_size_hw": [height, width], "gap": GAP, "header": HEADER, "composite_size_hw": list(canvas.shape[:2]), "reader_stretch_percentiles": list(READER_STRETCH), "cells": {}}
    for index, (key, title, shown) in enumerate(panels):
        row, col = divmod(index, 2)
        y0, x0 = row * (HEADER + height + GAP), col * (width + GAP)
        image = cell(ct, shown, mask)
        cv2.imwrite(str(cells / f"{key}_a70.png"), image, PNG)
        canvas[y0:y0 + HEADER, x0:x0 + width] = 0
        canvas[y0 + HEADER:y0 + HEADER + height, x0:x0 + width] = image
        cv2.putText(canvas, title, (x0 + 20, y0 + HEADER - 35), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 255, 255), 6, cv2.LINE_AA)
        layout["cells"][key] = {"x": x0, "y": y0 + HEADER, "title": title}
        del image
    cv2.imwrite(str(out / f"2x2_{args.name}.png"), canvas, PNG)
    cv2.imwrite(str(out / f"2x2_{args.name}_preview.png"), cv2.resize(canvas, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA))
    (cells / "layout.json").write_text(json.dumps(layout, indent=1))
    print(f"2x2 {canvas.shape[1]}x{canvas.shape[0]} px, cells {width}x{height}; {out / f'2x2_{args.name}.png'}; cells in {cells}")


if __name__ == "__main__":
    main()
