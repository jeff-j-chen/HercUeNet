"""Training label of the current PHerc0257 prize sheet from the hand drawing: dilated_inklabels/prizesheet_12_3.png (RGBA, drawn in an external program) ->
dilated_inklabels/20261203130000.png (single channel, 255 = ink, 0 elsewhere), in the orientation of our render. Since 2026-12-08 the drawing also carries TEXT BANDS (grey 127 = a band that
is full of text, 255 = the drawn letters inside it, 0 = everything else, i.e. the gaps between lines): they are split off into output/prize_prizesheet_12_3_flatboi/text_bands.png (255 = band or
ink) with the same orientation, and are NOT written into the training label (the trainers read 48..207 there as "unsure, ignore"). The orientation is DETECTED, never assumed: the drawing is scored in its four
orientations (as drawn, mirrored, flipped, rotated) against the maps of models that never saw it, and the best one must win by 0.05 AUC or the script stops.
History: the drawing of 2026-12-03 was a whole-width left-right mirror (AUC 0.59-0.62 as drawn, 0.75-0.84 mirrored); the redrawn file of 2026-12-07 is already aligned (0.83 as drawn, 0.60 mirrored),
so an unconditional mirror would have broken it. Run this again whenever the drawing changes. The label it replaces is copied to _ves_tmp/label_backups/ first.
   python3 utils/prepare_prize_label.py"""
import shutil
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np

SOURCE = REPO / "dilated_inklabels" / "prizesheet_12_3.png"
TARGET = REPO / "dilated_inklabels" / "20261203130000.png"
BANDS = REPO / "output" / "prize_prizesheet_12_3_flatboi" / "text_bands.png"
BANDS_FOR_HERCUENET = REPO / "dilated_inklabels" / "20261203130000_bands.png"  # utils/line_grid.py source "explicit"
INK_MIN, BAND_MIN = 200, 64  # grey >= 200 is ink; grey >= 64 is band or ink


def orientation_scores(label):
    """mean ROC-AUC of the drawing in each orientation against maps of models that never saw it (Studio base, Reader V4 released, scrollfiesta), on the papyrus."""
    sys.path.insert(0, str(REPO / "utils"))
    from eval_holdout_257 import metrics

    folder = REPO / "output" / "prize_prizesheet_12_3_flatboi"
    maps = [np.load(folder / name).astype(np.float32) for name in ("base_prob.npy", "readerv4_released/prob.npy", "scrollfiesta_p30m/prob.npy")]
    mask = cv2.imread(str(REPO / "masks/extras/prizesheet_12_3_flatboi.png"), cv2.IMREAD_GRAYSCALE) > 0
    transforms = {"as drawn": lambda a: a, "mirror left-right": lambda a: a[:, ::-1], "flip up-down": lambda a: a[::-1], "rotate 180": lambda a: a[::-1, ::-1]}
    rng = np.random.default_rng(0)
    scores = {}
    for name, transform in transforms.items():
        lab = np.ascontiguousarray(transform(label))
        region = mask & transform(mask)
        idx = rng.choice(np.flatnonzero(region.ravel()), 2_000_000, replace=False)
        scores[name] = float(np.mean([metrics(m.ravel()[idx], lab.ravel()[idx])["auc"] for m in maps]))
    return scores, transforms


def main() -> None:
    raw = cv2.imread(str(SOURCE), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"missing {SOURCE}")
    grey = raw if raw.ndim == 2 else raw[..., 0]
    scores, transforms = orientation_scores(grey >= INK_MIN)
    for name, value in scores.items():
        print(f"  orientation {name:18s} mean AUC {value:.4f}")
    best = max(scores, key=scores.get)
    runner_up = sorted(scores.values())[-2]
    if scores[best] - runner_up < 0.05:
        raise SystemExit(f"orientation unclear (best {best} {scores[best]:.3f}, next {runner_up:.3f}); check the drawing by eye")
    label = np.ascontiguousarray(transforms[best]((grey >= INK_MIN).astype(np.uint8) * 255))
    bands = np.ascontiguousarray(transforms[best]((grey >= BAND_MIN).astype(np.uint8) * 255))
    if TARGET.is_file():
        backups = REPO / "_ves_tmp" / "label_backups"
        backups.mkdir(parents=True, exist_ok=True)
        stamp = f"{int(TARGET.stat().st_mtime)}_{int((cv2.imread(str(TARGET), 0) >= 128).sum())}px"
        if not (backups / f"20261203130000_{stamp}.png").is_file():
            shutil.copy2(TARGET, backups / f"20261203130000_{stamp}.png")
    cv2.imwrite(str(TARGET), label)
    cv2.imwrite(str(BANDS), bands)
    cv2.imwrite(str(BANDS_FOR_HERCUENET), bands)
    print(f"{BANDS}: {int((bands > 0).sum())} band-or-ink px ({100 * float((label[bands > 0] > 0).mean()):.1f}% of them ink)")
    print(f"{TARGET}: {label.shape}, {int((label >= 128).sum())} ink px; orientation chosen from {SOURCE.name}: {best}")


if __name__ == "__main__":
    main()
