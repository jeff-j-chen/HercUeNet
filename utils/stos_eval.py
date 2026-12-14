"""AUC of stos prize-sheet runs (utils/stos_prize.py output dirs) against the prize-sheet label, inside the run's region, on pixels within 48 px of label ink ("ring", as eval_holdout_257)
and over the whole region. Reported for: each normal offset, the mean over offsets, and the offset-0 / mean maps Gaussian-smoothed (sigma 8 px).
   python3 utils/stos_eval.py DIR [DIR ...] [--label dilated_inklabels/20261203130000.png]"""
import argparse
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np
from scipy.stats import rankdata


def auc(score: np.ndarray, truth: np.ndarray) -> float:
    n1 = int(truth.sum())
    n0 = len(truth) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(score)[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--label", type=Path, default=REPO / "dilated_inklabels" / "20261203130000.png")
    ap.add_argument("--sigma", type=float, default=8.0)
    args = ap.parse_args()
    label_full = cv2.imread(str(args.label), cv2.IMREAD_GRAYSCALE) >= 128
    for d in args.dirs:
        meta = json.loads((d / "meta.json").read_text())
        r0, r1, c0, c1 = meta["region"]
        maps = np.load(d / "prob_f16.npy", mmap_mode="r")
        lab = label_full[r0:r1, c0:c1]
        zero = int(np.argmin(np.abs(meta["offsets"])))
        seen = np.asarray(maps[zero]) > 0
        ring = cv2.dilate(lab.astype(np.uint8), np.ones((97, 97), np.uint8)) > 0

        def score(prob):
            return f"ring {auc(prob[seen & ring], lab[seen & ring]):.3f} all {auc(prob[seen], lab[seen]):.3f}"

        per = [np.asarray(m, np.float32) for m in maps]
        mean = np.mean(per, 0)
        smooth = lambda a: cv2.GaussianBlur(a, (0, 0), args.sigma)
        print(f"{d.name}: lut {Path(meta['lut']).stem} U={meta['upsample']}")
        print("   offsets  " + " | ".join(f"{o:+.0f}: {auc(p[seen & ring], lab[seen & ring]):.3f}" for o, p in zip(meta["offsets"], per)))
        print(f"   offset0 {score(per[zero])};  mean {score(mean)};  smooth(offset0) {score(smooth(per[zero]))};  smooth(mean) {score(smooth(mean))}")
        print(f"   mean prob over label {per[zero][seen & lab].mean():.4f} vs ring-background {per[zero][seen & ring & ~lab].mean():.4f}")


if __name__ == "__main__":
    main()
