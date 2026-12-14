"""Per-run figures of a HercUeNet prize-sheet map (output/hercuenet_257/<run>/prob.npy), always at the render's own pixel grid:
  a70.png        max of 8 CT layers under the probability at 70% opacity (the standard figure of the 2D models)
  lines.png      white-on-black probability (p55 -> p99.5 over the papyrus) with the text-band outlines in red and the drawn ink in cyan: ink between the lines and bald lines show at a glance
  metrics.json   utils.line_metrics for the map
   python3 -m utils.hercuenet_257_report RUN_DIR [RUN_DIR ...]
   python3 -m utils.hercuenet_257_report --grid --name NAME LABEL=RUN_DIR [LABEL=RUN_DIR ...]      2-column full-resolution grid (utils/grid_prize_steps.py) + the metrics table"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np

from utils import line_metrics

SHEET = REPO / "output" / "prize_prizesheet_12_3_flatboi"
ALPHA = 0.7


def ct_projection() -> np.ndarray:
    planes = np.load(SHEET / "planes16_front.npy", mmap_mode="r")
    return np.clip(np.asarray(planes[4:12]).max(0).astype(np.float32), 0, 200) / 200 * 255


def figures(run_dir: Path) -> dict:
    prob = np.nan_to_num(np.load(run_dir / "prob.npy").astype(np.float32), nan=0.0)
    g = line_metrics.geometry()
    mask = g["mask"]
    overlay = np.rint((1 - ALPHA) * ct_projection() + ALPHA * np.clip(prob, 0, 1) * 255).astype(np.uint8)
    overlay[~mask] = 0
    cv2.imwrite(str(run_dir / "a70.png"), overlay, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    low, high = np.percentile(prob[mask], (55, 99.5))
    white = np.where(mask, np.rint(np.clip((prob - low) / max(float(high - low), 1e-6), 0, 1) * 255), 0).astype(np.uint8)
    rgb = cv2.cvtColor(white, cv2.COLOR_GRAY2BGR)
    edge = cv2.morphologyEx(g["band"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
    rgb[edge] = (0, 0, 255)
    ink_edge = cv2.morphologyEx(g["ink"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    rgb[ink_edge] = (255, 255, 0)
    cv2.imwrite(str(run_dir / "lines.png"), rgb, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    results = line_metrics.evaluate(prob)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=1))
    to_tensorboard(run_dir, results, overlay, rgb, g)
    return results


def to_tensorboard(run_dir: Path, results: dict, a70: np.ndarray, lines_bgr: np.ndarray, g: dict, step: int = 2) -> None:
    """the Line/* scalars of a run into its TensorBoard dir runs/hercuenet257_<arm> (head 0 of a dual-head run goes to Line_head0/*); no images (the 2x2 figure is the trainer's)."""
    name = run_dir.name
    head0 = name.endswith("_h0")
    arm = name[:-3] if head0 else name
    log = REPO / "runs" / f"hercuenet257_{arm}"
    if not log.is_dir():
        return
    from torch.utils.tensorboard import SummaryWriter

    prefix = "Line_head0" if head0 else "Line"
    tag = f"{prefix}/s20261203130000"
    writer = SummaryWriter(str(log))
    for region, values in results.items():
        for key, value in values.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                writer.add_scalar(f"{tag}/{region}/{key}", float(value), step)
    writer.flush()
    writer.close()


def grid(items: list[str], name: str) -> None:
    results, maps = {}, []
    for item in items:
        label, folder = item.split("=", 1)
        results[label] = json.loads((Path(folder) / "metrics.json").read_text())
        maps.append(f"{label}={Path(folder) / 'prob.npy'}")
    text = "## validation third (left 25%: letters never trained on)\n\n" + line_metrics.table(results, "val") + "\n\n## whole sheet\n\n" + line_metrics.table(results, "all") + "\n"
    out = REPO / "output" / "hercuenet_257"
    (out / f"table_{name}.md").write_text(text)
    print(text)
    subprocess.run([sys.executable, str(REPO / "utils" / "grid_prize_steps.py"), "--name", f"hercuenet_{name}", "--maps", *maps], check=True, cwd=REPO)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="+")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--name", default="arms")
    args = ap.parse_args()
    if args.grid:
        grid(args.items, args.name)
    else:
        for folder in args.items:
            figures(Path(folder))
            print(f"[report] {folder}", flush=True)


if __name__ == "__main__":
    main()
