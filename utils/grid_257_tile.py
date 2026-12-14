"""2x2 figure of one hx6 tile from the cached raw maps of utils/ensemble_257_labelled.py: studio | readerv4 / v8-in | zscore, each over the 8-layer CT max
(clipped 0..200) at the same opacity. Stretches (percentiles of the model's map over the tile's papyrus): studio p1 -> 0, readerv4 p60 -> 0 (and p99 -> 1: a relative score, not a probability), v8-in p50 -> 0, the others up to p99.5 -> 1.
The z-score panel is the mean of the z-scored stretched maps, shown from its p1 to p99.5, with the hand drawing dilated_inklabels/<tile>.png (255 = ink) over it in light red at 50%.
This is the standard figure of utils/ensemble_257_labelled.py (called for every tile it infers).
   python3 utils/grid_257_tile.py r330_c25088 [--alpha 0.7]   -> output/ensemble_257_labelled/grid2x2/<tile>.png (+ _preview.png at 1/4 size) and cells/<tile>_<model>.png (each cell alone, full tile resolution, no text)"""
import argparse
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np

RAW = REPO / "output" / "ensemble_257_labelled" / "raw"
FLOOR = {"studio": 1.0, "reader": 60.0, "v8in": 50.0}
HIGH = {"studio": 99.5, "reader": 99.0, "v8in": 99.5}  # every Reader V4 map is stretched p60-p99
LABEL = {"studio": "Studio", "reader": "Reader V4", "v8in": "v8-in"}


LABEL_COLOR_BGR = (110, 110, 255)  # light red
LABEL_ALPHA = 0.5


def make_grid(tile: str, alpha: float = 0.7) -> Path:
    mask = np.load(RAW / f"{tile}_mask.npy")
    ct = np.clip(np.load(RAW / f"{tile}_ct.npy").astype(np.float32), 0, 200) / 200 * 255
    shown = {}
    for model, floor in FLOOR.items():
        raw = np.load(RAW / f"{tile}_{model}.npy").astype(np.float32)
        low, high = np.percentile(raw[mask], (floor, HIGH[model]))
        shown[model] = np.clip((raw - low) / max(float(high - low), 1e-6), 0, 1)
    z = np.mean([(m - m[mask].mean()) / max(float(m[mask].std()), 1e-6) for m in shown.values()], axis=0)
    low, high = np.percentile(z[mask], (1, 99.5))
    shown["zscore"] = np.clip((z - low) / max(float(high - low), 1e-6), 0, 1)

    drawing = cv2.imread(str(REPO / "dilated_inklabels" / f"{tile}.png"), cv2.IMREAD_GRAYSCALE)
    ink = drawing >= 128 if drawing is not None and drawing.shape == mask.shape else None
    if ink is None:
        print(f"[grid] {tile}: no drawing of the tile's size in dilated_inklabels/, no red overlay", flush=True)

    out = REPO / "output" / "ensemble_257_labelled" / "grid2x2"
    cells = out / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    height, width = ct.shape
    gap, header = 12, 110  # titles sit in a strip ABOVE each row, never on a cell: the cells stay exactly the tile's pixel grid

    def cell(name):
        overlay = np.rint((1 - alpha) * ct + alpha * shown[name] * 255).astype(np.uint8)
        overlay[~mask] = 0
        image = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
        if name == "zscore" and ink is not None:
            image[ink] = np.rint((1 - LABEL_ALPHA) * image[ink] + LABEL_ALPHA * np.array(LABEL_COLOR_BGR)).astype(np.uint8)
        cv2.imwrite(str(cells / f"{tile}_{name}.png"), image)  # one full-resolution cell on its own (crop and label over it directly)
        return image

    canvas = np.full((2 * (header + height) + gap, 2 * width + gap, 3), 128, np.uint8)
    layout = (("studio", f"{LABEL['studio']} p1-p99.5"), ("reader", f"{LABEL['reader']} p60-p99")), (("v8in", f"{LABEL['v8in']} p50-p99.5"), ("zscore", "z-score mean + label (red)"))
    for row, pair in enumerate(layout):
        y0 = row * (header + height + gap)
        canvas[y0:y0 + header] = 0
        for col, (name, text) in enumerate(pair):
            x0 = col * (width + gap)
            canvas[y0 + header:y0 + header + height, x0:x0 + width] = cell(name)
            cv2.putText(canvas, text, (x0 + 20, y0 + header - 30), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 255, 255), 6, cv2.LINE_AA)
    cv2.imwrite(str(out / f"{tile}.png"), canvas)
    cv2.imwrite(str(out / f"{tile}_preview.png"), cv2.resize(canvas, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    return out / f"{tile}.png"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tile")
    ap.add_argument("--alpha", type=float, default=0.7)
    args = ap.parse_args()
    print(make_grid(args.tile, args.alpha))


if __name__ == "__main__":
    main()
