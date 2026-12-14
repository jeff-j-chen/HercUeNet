"""Score prize-sheet probability maps for the text-band (line prior) experiments. Everything against dilated_inklabels/20261203130000.png and
output/prize_prizesheet_12_3_flatboi/text_bands.png (255 = text band or ink; the rest = gaps between the lines), inside the papyrus mask.
  heldout ring AUC    left HOLDOUT of the sheet (never trained on in --holdout-left runs, 128 px boundary band skipped), pixels within 48 px of ink: the metric of the earlier runs
  heldout band AUC    same region, pixels inside the bands only: ink vs the rest of the text band (the hidden letters count as negatives, so it is pessimistic; compare runs, not to 1)
  gap/band ratio      mean probability in the gaps / in the bands (held-out and whole sheet): how much ink is predicted between the lines
  band>0.5, gap>0.5   share of pixels with p > 0.5 in the bands / in the gaps (whole sheet); the text bands are expected to hold ~15% ink
   python3 utils/eval_line_methods.py name=path.npy [name=path.npy ...] [--out DIR]"""
import argparse
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np
from scipy.stats import rankdata

SHEET = REPO / "output" / "prize_prizesheet_12_3_flatboi"


def auc(score, truth):
    n1 = int(truth.sum())
    n0 = len(truth) - n1
    return float((rankdata(score)[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", nargs="+", metavar="NAME=PATH")
    ap.add_argument("--holdout", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=SHEET / "line_methods")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(REPO / "masks/extras/prizesheet_12_3_flatboi.png"), cv2.IMREAD_GRAYSCALE) > 0
    ink = cv2.imread(str(REPO / "dilated_inklabels/20261203130000.png"), cv2.IMREAD_GRAYSCALE) >= 128
    band = (cv2.imread(str(SHEET / "text_bands.png"), cv2.IMREAD_GRAYSCALE) > 0) & mask
    gap = mask & ~band
    cut = int(round(args.holdout * mask.shape[1]))
    held = np.zeros_like(mask)
    held[:, :cut - 128] = True
    ring = (cv2.dilate(ink.astype(np.uint8), np.ones((97, 97), np.uint8)) > 0) & mask
    rng = np.random.default_rng(0)

    def sample(region, n=1_500_000):
        idx = np.flatnonzero(region.ravel())
        return idx if len(idx) <= n else rng.choice(idx, n, replace=False)

    ring_idx, band_idx = sample(held & ring), sample(held & band)
    rows = {}
    for item in args.maps:
        name, path = item.split("=", 1)
        prob = np.load(path, mmap_mode="r")
        flat = np.asarray(prob).ravel().astype(np.float32)
        row = {"heldout_ring_auc": auc(flat[ring_idx], ink.ravel()[ring_idx]), "heldout_band_auc": auc(flat[band_idx], ink.ravel()[band_idx])}
        for tag, region in (("heldout", held), ("sheet", mask)):
            gm, bm = flat[(region & gap).ravel()].mean(), flat[(region & band).ravel()].mean()
            row[f"{tag}_gap_mean"], row[f"{tag}_band_mean"], row[f"{tag}_gap_over_band"] = float(gm), float(bm), float(gm / max(bm, 1e-9))
        row["sheet_band_gt05"] = float((flat[band.ravel()] > 0.5).mean())
        row["sheet_gap_gt05"] = float((flat[gap.ravel()] > 0.5).mean())
        rows[name] = row
        print(f"{name:14s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=1))
    header = ["method", "heldout ring AUC", "heldout band AUC", "gap/band ratio (held-out)", "gap/band ratio (sheet)", "band p>0.5", "gap p>0.5"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['heldout_ring_auc']:.3f} | {r['heldout_band_auc']:.3f} | {r['heldout_gap_over_band']:.3f} | {r['sheet_gap_over_band']:.3f} | {r['sheet_band_gt05']:.3f} | {r['sheet_gap_gt05']:.3f} |")
    (args.out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
