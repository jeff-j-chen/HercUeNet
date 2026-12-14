"""Side-by-side crops + scores of the finished prize-sheet maps (prizesheet_12_3_flatboi) around the densest hand-labelled area, label outlined in red.
Each panel: the model's map stretched from its floor percentile (studio/scrollfiesta p1, reader p25, v8-in p50) to p99.5 over the whole sheet's papyrus.
Scores: ROC-AUC / AP / best F1 against the hand label on the right 75% of the sheet and on the left 25% (the part the 'right 75%' runs never saw).
   python3 utils/compare_prize_models.py [--crop-h 700 --crop-w 1400]  -> output/prize_prizesheet_12_3_flatboi/compare/{crops.png,scores.md}"""
import argparse
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "utils"))

import cv2
import numpy as np

from eval_holdout_257 import metrics

D = REPO / "output" / "prize_prizesheet_12_3_flatboi"
BAND = 128
# name, path, floor percentile, what the model saw of the prize-sheet label
MAPS = [
    ("scrollfiesta main_p30m (released)", D / "scrollfiesta_p30m/prob.npy", 1, "never"),
    ("Reader V4 released", D / "readerv4_released/prob.npy", 25, "never"),
    ("Reader V4 regular ft, step 1000", D / "readerv4_ft1000/prob.npy", 25, "right 75%"),
    ("Reader V4 CRANKED, step 4000", D / "readerv4_force_4000/prob.npy", 25, "all"),
    ("v8-in regular ft, epoch 1", D / "v8in_ho_epoch1/prob.npy", 50, "right 75%"),
    ("v8-in CRANKED, epoch 3", D / "v8in_force_epoch3/prob.npy", 50, "all"),
    ("Studio regular ft, step 500", D / "only257_final_test_s500/step_000500_prob.npy", 1, "all"),
    ("Studio hard (lr 1e-4), step 2000", D / "studio_hard_s2000/step_002000_prob.npy", 1, "right 75%"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop-h", type=int, default=700)
    ap.add_argument("--crop-w", type=int, default=1400)
    args = ap.parse_args()
    out = D / "compare"
    out.mkdir(exist_ok=True)
    mask = cv2.imread(str(REPO / "masks/extras/prizesheet_12_3_flatboi.png"), cv2.IMREAD_GRAYSCALE) > 0
    label = cv2.imread(str(REPO / "dilated_inklabels/20261203130000.png"), cv2.IMREAD_GRAYSCALE) >= 128
    height, width = label.shape
    ch, cw = args.crop_h, args.crop_w
    cut = int(0.25 * width)
    _, y, x = max((int(label[y:y + ch, x:x + cw].sum()), y, x) for y in range(0, height - ch, 100) for x in range(cut + BAND, width - cw, 200))
    ct = np.clip(np.asarray(np.load(D / "planes16_front.npy", mmap_mode="r")[4:12, y:y + ch, x:x + cw]).max(0).astype(np.float32), 0, 200) / 200 * 255
    contours, _ = cv2.findContours(label[y:y + ch, x:x + cw].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rng = np.random.default_rng(0)
    columns = np.arange(width)[None, :]
    regions = {}
    for key, keep in (("right", columns >= cut + BAND), ("left", columns < cut - BAND)):
        idx = np.flatnonzero((mask & keep).ravel())
        regions[key] = rng.choice(idx, min(4_000_000, len(idx)), replace=False)
    lab = label.ravel()
    panels, rows = [], []
    for name, path, floor, saw in MAPS:
        if not path.is_file():
            print(f"[compare] missing {path}", flush=True)
            continue
        prob = np.load(path).astype(np.float32)
        low, high = np.percentile(prob[mask][::7], (floor, 99.5))
        view = np.rint(np.clip((prob[y:y + ch, x:x + cw] - low) / max(float(high - low), 1e-9), 0, 1) * 255).astype(np.uint8)
        rgb = cv2.cvtColor(np.rint(0.4 * ct + 0.6 * view).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        cv2.drawContours(rgb, contours, -1, (60, 60, 255), 2)
        cv2.rectangle(rgb, (0, 0), (cw, 44), (0, 0, 0), -1)
        cv2.putText(rgb, f"{name}  [label seen: {saw}]", (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 255), 2, cv2.LINE_AA)
        panels.append(rgb)
        flat = prob.ravel()
        r, l = metrics(flat[regions["right"]], lab[regions["right"]]), metrics(flat[regions["left"]], lab[regions["left"]])
        rows.append((name, saw, r, l))
        print(f"[compare] {name}: right75 auc {r['auc']} ap {r['ap']} | left25 auc {l['auc']} ap {l['ap']}", flush=True)
        del prob, flat
    if len(panels) % 2:
        panels.append(np.zeros_like(panels[0]))
    grid = np.vstack([np.hstack([panels[i], np.full((ch, 10, 3), 90, np.uint8), panels[i + 1]]) for i in range(0, len(panels), 2)])
    cv2.imwrite(str(out / "crops.png"), grid)
    table = ["| model | label seen | right-75% AUC | AP | best F1 | left-25% AUC | AP | mean on / off ink (right 75%) |", "|---|---|---|---|---|---|---|---|"]
    table += [f"| {n} | {s} | {r['auc']} | {r['ap']} | {r['best_f1']} | {l['auc']} | {l['ap']} | {r['mean_on_ink']} / {r['mean_off_ink']} |" for n, s, r, l in rows]
    (out / "scores.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))
    print(f"crop at y{y} x{x}")


if __name__ == "__main__":
    main()
