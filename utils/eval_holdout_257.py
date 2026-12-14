"""Held-out evaluation on the prize sheet (prizesheet_12_3_flatboi): the left HOLDOUT of its width, which the --holdout-left runs never saw, scored against the hand label
dilated_inklabels/20261203130000.png inside the papyrus mask (a 128 px band at the boundary is skipped: the models read 16 px+ of context across it).
Scale-free metrics, so Studio / reader / v8-in maps compare: ROC-AUC, average precision, best-F1 (dice at the best threshold), and the mean probability on / off ink.
   python3 utils/eval_holdout_257.py --maps base=output/.../base_prob.npy hard500=output/.../step_000500_prob.npy ... [--holdout 0.25] [--out DIR]
-> DIR/holdout_metrics.json + .md table, and DIR/holdout_crop_<name>.png (p55-p99.5 stretch of the held-out region, labels outlined) per map."""
import argparse
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np

SHEET = "prizesheet_12_3_flatboi"
ALIAS = "20261203130000"
BAND = 128


def load_map(path: str) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(str(path)).astype(np.float32)
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)


def metrics(score: np.ndarray, label: np.ndarray) -> dict:
    order = np.argsort(-score, kind="stable")
    y = label[order].astype(np.float64)
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    positives, negatives = tp[-1], fp[-1]
    precision, recall = tp / np.maximum(tp + fp, 1), tp / max(positives, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1))
    auc = float(np.trapz(recall, fp / max(negatives, 1)))
    ap = float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))
    return {"auc": round(auc, 4), "ap": round(ap, 4), "best_f1": round(float(f1[best]), 4), "best_f1_precision": round(float(precision[best]), 4),
            "best_f1_recall": round(float(recall[best]), 4), "mean_on_ink": round(float(score[label].mean()), 4), "mean_off_ink": round(float(score[~label].mean()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="+", required=True, help="name=path of a probability map (.npy / .tif / .png) of the whole prize sheet")
    ap.add_argument("--holdout", type=float, default=0.25)
    ap.add_argument("--flip-label", action="store_true", help="OBSOLETE since 2026-12-07: dilated_inklabels/20261203130000.png is already mirrored (utils/prepare_prize_label.py); only for scoring with the old unmirrored file")
    ap.add_argument("--whole", action="store_true", help="score the whole sheet instead of only the held-out left part (for maps of models that never saw the label)")
    ap.add_argument("--ring", type=int, default=48, help="px around labelled ink for the ring metrics (the label is sparse: unlabelled letters elsewhere count as background)")
    ap.add_argument("--out", default=str(REPO / "output" / f"prize_{SHEET}" / "holdout_eval"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mask = cv2.imread(str(REPO / "masks" / "extras" / f"{SHEET}.png"), cv2.IMREAD_GRAYSCALE) > 0
    label = cv2.imread(str(REPO / "dilated_inklabels" / f"{ALIAS}.png"), cv2.IMREAD_GRAYSCALE) >= 128
    if args.flip_label:
        label = np.ascontiguousarray(label[:, ::-1])
    cut = int(round(args.holdout * mask.shape[1]))
    region = np.zeros_like(mask)
    region[:, :max(cut - BAND, 0)] = True
    if args.whole:
        region = np.ones_like(mask)
        cut = mask.shape[1]
    region &= mask
    near = cv2.dilate(label.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.ring + 1, 2 * args.ring + 1))) > 0
    ring = region & near
    print(f"ring ({args.ring} px around labelled ink): {int(ring.sum())} px, {100 * (label & ring).sum() / max(ring.sum(), 1):.1f}% ink")
    print(f"held-out region: left {cut} px, scored {int(region.sum())} papyrus px, {int((label & region).sum())} ink px ({100 * (label & region).sum() / region.sum():.1f}%)")
    rows, results = [], {}
    for item in args.maps:
        name, path = item.split("=", 1)
        prob = load_map(path)
        if prob.shape != mask.shape:
            raise SystemExit(f"{name}: map {prob.shape} differs from the sheet {mask.shape}")
        results[name] = metrics(prob[region], label[region])
        results[name].update({f"ring_{k}": v for k, v in metrics(prob[ring], label[ring]).items() if k in ("auc", "ap", "best_f1")})
        lo, hi = np.percentile(prob[region], (55, 99.5))
        view = np.rint(np.clip((prob - lo) / max(float(hi - lo), 1e-9), 0, 1) * 255).astype(np.uint8)[:, :cut]
        rgb = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        contours, _ = cv2.findContours(label[:, :cut].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (0, 0, 255), 1)
        cv2.imwrite(str(out / f"holdout_crop_{name}.png"), rgb)
        rows.append((name, results[name]))
        print(name, results[name], flush=True)
    (out / "holdout_metrics.json").write_text(json.dumps(results, indent=1))
    table = ["| model | AUC | AP | best F1 | ring AUC | ring AP | ring best F1 | mean on ink | mean off ink |", "|---|---|---|---|---|---|---|---|---|"]
    table += [f"| {n} | {m['auc']} | {m['ap']} | {m['best_f1']} | {m['ring_auc']} | {m['ring_ap']} | {m['ring_best_f1']} | {m['mean_on_ink']} | {m['mean_off_ink']} |" for n, m in rows]
    (out / "holdout_metrics.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
