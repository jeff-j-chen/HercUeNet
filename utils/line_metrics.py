"""Line-prior metrics for the PHerc0257 prize sheet: how much ink does a model find, WHERE, and how evenly. AUC / PR-AUC are only reported as a footnote (they do not
measure readability, and the drawn letters are the easy ones).

Geometry (all from the hand drawing): text BANDS dilated_inklabels/20261203130000_bands.png (the lines "are full of text", ~13% ink pixels), GAPS = the stretches
between two bands (as utils/line_grid.explicit_line_cells, at pixel level, 24 px away from both bands), the drawn letters (ink label), the validation third (left 25%, no
label of it was ever trained on, a 128 px strip at the boundary is skipped) and the training region.

Operating point: the scale-free threshold tau13 at which 13% of the band pixels of the region are predicted ink (so models with different calibrations compare;
a Reader-V4-like relative score works too). At tau13:
  gap_rate / selectivity   share of gap pixels predicted ink; selectivity = clip(1 - gap_rate / 0.13, 0, 1)   (1 = no ink between the lines, 0 = ink everywhere equally)
  bald_frac / hot_frac     share of the 128 px band windows with < 3% / > 30% predicted ink (13% expected): bald spots and saturated blobs
  gini                     inequality of the per-window ink share along the lines
  line_balance             median over the lines of (weakest eighth of the line / its mean): a line with ink only at its left end scores ~0
  recall13 / lift13        share of the DRAWN ink above tau13 (validation = letters the model never saw), lift = recall / 0.13 (chance)
At the native calibration (probability 0.5, or the given stretch):
  band_rate@0.5, gap_rate@0.5, overprediction = band_rate@0.5 / 0.13   (>1 paints too much ink in the lines: unreadable), mid_share = share of band pixels at 0.2..0.8
  line_score = selectivity x (1 - bald_frac) x (1 - hot_frac) x line_balance x calibration, calibration = clip(1 - |band_rate@0.5 - 0.13| / 0.13, 0, 1)
   python3 -m utils.line_metrics NAME=prob.npy [NAME=prob.npy ...] [--out DIR]"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np
from scipy.stats import rankdata

ALIAS = "20261203130000"
LINE_INK = 0.13
HOLDOUT = 0.25
EDGE_PX, CLOSE_PX, WINDOW = 24, 600, 128
BALD, HOT = 0.03, 0.30


@functools.lru_cache(maxsize=1)
def geometry() -> dict:
    mask = cv2.imread(str(REPO / "masks" / f"{ALIAS}.png"), cv2.IMREAD_GRAYSCALE) > 0
    band = (cv2.imread(str(REPO / "dilated_inklabels" / f"{ALIAS}_bands.png"), cv2.IMREAD_GRAYSCALE) > 0) & mask
    ink = cv2.imread(str(REPO / "dilated_inklabels" / f"{ALIAS}.png"), cv2.IMREAD_GRAYSCALE) >= 128
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_PX + 1,) * 2)
    closed = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, CLOSE_PX))) > 0
    gap = (cv2.erode((closed & ~band).astype(np.uint8), disc) > 0) & mask
    lines = cv2.connectedComponents(cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), connectivity=8)[1]
    cut = int(round(HOLDOUT * mask.shape[1]))
    columns = np.arange(mask.shape[1])
    regions = {"all": np.ones(mask.shape[1], bool), "val": columns < cut - WINDOW, "train": columns >= cut + WINDOW}
    return {"mask": mask, "band": band, "ink": ink, "gap": gap, "lines": lines, "regions": regions}


def auc(score: np.ndarray, truth: np.ndarray) -> float:
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    return float((rankdata(score)[truth].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def gini(values: np.ndarray) -> float:
    values = np.sort(values.astype(np.float64))
    if values.size == 0 or values.sum() <= 0:
        return float("nan")
    index = np.arange(1, values.size + 1)
    return float((2 * (index * values).sum() / (values.size * values.sum())) - (values.size + 1) / values.size)


def region_metrics(prob: np.ndarray, g: dict, name: str, native: float = 0.5) -> dict:
    columns = g["regions"][name]
    sel = np.zeros_like(g["mask"])
    sel[:, columns] = True
    band, gap, ink = g["band"] & sel, g["gap"] & sel, g["ink"] & sel & g["mask"]
    tau = float(np.quantile(prob[band], 1 - LINE_INK))
    on = prob >= tau
    out = {"tau13": tau, "band_px": int(band.sum()), "gap_px": int(gap.sum()), "ink_px": int(ink.sum())}
    out["gap_rate"] = float(on[gap].mean())
    out["selectivity"] = float(np.clip(1 - out["gap_rate"] / LINE_INK, 0, 1))

    # 128 px windows entirely inside a band
    h, w = prob.shape
    rows, cols = h // WINDOW, w // WINDOW
    cover = band[:rows * WINDOW, :cols * WINDOW].reshape(rows, WINDOW, cols, WINDOW).mean((1, 3))
    share = on[:rows * WINDOW, :cols * WINDOW].reshape(rows, WINDOW, cols, WINDOW).mean((1, 3))
    shares = share[cover >= 0.95]
    out["windows"] = int(shares.size)
    out["bald_frac"] = float((shares < BALD).mean()) if shares.size else float("nan")
    out["hot_frac"] = float((shares > HOT).mean()) if shares.size else float("nan")
    out["gini"] = gini(shares) if shares.size else float("nan")

    # line balance: eight equal x-segments of every line's extent inside the region
    balances = []
    for line in np.unique(g["lines"][band]):
        if line == 0:
            continue
        pixels = (g["lines"] == line) & band
        if pixels.sum() < 20_000:
            continue
        xs = np.nonzero(pixels.any(0))[0]
        edges = np.linspace(xs.min(), xs.max() + 1, 9).astype(int)
        parts = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = pixels[:, a:b]
            parts.append(on[:, a:b][m].mean() if m.sum() > 500 else np.nan)
        parts = np.array(parts)
        if np.isfinite(parts).sum() >= 4 and np.nanmean(parts) > 0:
            balances.append(float(np.nanmin(parts) / np.nanmean(parts)))
    out["line_balance"] = float(np.median(balances)) if balances else float("nan")
    out["lines"] = len(balances)

    out["recall13"] = float(on[ink].mean()) if ink.any() else float("nan")
    out["lift13"] = out["recall13"] / LINE_INK if ink.any() else float("nan")
    out["band_rate@native"] = float((prob[band] >= native).mean())
    out["gap_rate@native"] = float((prob[gap] >= native).mean())
    out["overprediction"] = out["band_rate@native"] / LINE_INK
    out["mid_share"] = float(((prob[band] > 0.2) & (prob[band] < 0.8)).mean())
    out["calibration"] = float(np.clip(1 - abs(out["band_rate@native"] - LINE_INK) / LINE_INK, 0, 1))
    balance = out["line_balance"] if np.isfinite(out["line_balance"]) else 0.0
    out["line_score"] = float(out["selectivity"] * (1 - out["bald_frac"]) * (1 - out["hot_frac"]) * balance * out["calibration"])

    rng = np.random.default_rng(0)
    idx = np.flatnonzero(band.ravel())
    idx = idx if len(idx) <= 1_500_000 else rng.choice(idx, 1_500_000, replace=False)
    out["auc_in_band"] = auc(prob.ravel()[idx], ink.ravel()[idx])
    return out


def evaluate(prob: np.ndarray, native: float = 0.5) -> dict:
    g = geometry()
    if prob.shape != g["mask"].shape:
        raise SystemExit(f"map {prob.shape} differs from the sheet {g['mask'].shape}")
    return {name: region_metrics(prob, g, name, native) for name in ("val", "train", "all")}


COLUMNS = (("line_score", "line score"), ("selectivity", "selectivity"), ("bald_frac", "bald"), ("hot_frac", "hot"), ("line_balance", "balance"), ("lift13", "lift@13%"),
           ("overprediction", "over-pred."), ("gap_rate@native", "gap@0.5"), ("mid_share", "mid"), ("auc_in_band", "AUC (band)"))


def table(results: dict, region: str) -> str:
    lines = ["| method | " + " | ".join(label for _, label in COLUMNS) + " |", "|" + "---|" * (len(COLUMNS) + 1)]
    for name, regions in results.items():
        r = regions[region]
        lines.append(f"| {name} | " + " | ".join(f"{r[key]:.3f}" for key, _ in COLUMNS) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("maps", nargs="+", metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "hercuenet_257" / "metrics")
    ap.add_argument("--native", type=float, default=0.5, help="the model's own probability threshold")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for item in args.maps:
        name, path = item.split("=", 1)
        results[name] = evaluate(np.load(path, mmap_mode="r").astype(np.float32), args.native)
        v = results[name]["val"]
        print(f"{name:28s} val: score {v['line_score']:.3f} selectivity {v['selectivity']:.2f} bald {v['bald_frac']:.2f} hot {v['hot_frac']:.2f} "
              f"balance {v['line_balance']:.2f} lift {v['lift13']:.2f} overpred {v['overprediction']:.2f}", flush=True)
    stamp = "_".join(sorted(results))[:80]
    (args.out / f"line_metrics_{stamp}.json").write_text(json.dumps(results, indent=1))
    text = "## validation third (left 25%: letters never trained on)\n\n" + table(results, "val") + "\n\n## whole sheet\n\n" + table(results, "all") + "\n"
    (args.out / f"line_metrics_{stamp}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
