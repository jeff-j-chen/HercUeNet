"""scrollfiesta main_p30m (Hob3rMallow/scrollfiesta_public models/main_p30m) on the current PHerc0257 prize sheet (prizesheet_12_3_flatboi).
Input: the 21 planes zarr[3:24] of the 28-layer render (the surface, flat depth 13, is image 10 as the model expects), uint8, forward order.
The model is direction-sensitive (README: ink 0.647 in the recorded order, 0.123 reversed), so a crop around the densest hand-labelled area is predicted forward and with --reverse
and the direction with the higher ink-vs-background contrast (mean on labelled ink minus mean elsewhere) is used for the whole sheet (--direction forces one).
   python3 utils/predict_scrollfiesta_prize.py [--direction forward|reverse]
-> output/prize_prizesheet_12_3_flatboi/scrollfiesta_p30m/prob.npy (float32 [0, 1]), prob_<direction>_crop.npy, direction.json, and the standard figures
   (white-on-black p55 stretch + overlay) via utils/viz_studio_257_final.py --external under output/prize_prizesheet_12_3_flatboi/scrollfiesta_p30m_figs/."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np

FIESTA = REPO / "_ves_tmp" / "scrollfiesta"
SHEET = "prizesheet_12_3_flatboi"
OUT = REPO / "output" / f"prize_{SHEET}" / "scrollfiesta_p30m"


def predict(volume_path: Path, out_tif: Path, reverse: bool) -> np.ndarray:
    import tifffile

    command = [str(FIESTA / "venv/bin/python"), "scripts/ink/predict.py", str(volume_path), str(out_tif), "--device", "cuda"] + (["--reverse"] if reverse else [])
    subprocess.run(command, cwd=FIESTA / "repo", check=True)
    return tifffile.imread(out_tif).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", choices=("forward", "reverse"), default=None)
    ap.add_argument("--crop-only", action="store_true", help="only the direction test on the crop (the model needs ~10 GB of GPU memory: fits next to a 12 GB training)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stack = OUT / "stack21.npy"
    if not stack.is_file():
        import zarr

        np.save(stack, np.clip(np.asarray(zarr.open(str(REPO / "ves_zarrs2" / f"{SHEET}.zarr"), mode="r")[3:24]), 0, 255).astype(np.uint8))
    volume = np.load(stack, mmap_mode="r")
    mask = cv2.imread(str(REPO / "masks" / "extras" / f"{SHEET}.png"), cv2.IMREAD_GRAYSCALE) > 0
    label = cv2.imread(str(REPO / "dilated_inklabels" / "20261203130000.png"), cv2.IMREAD_GRAYSCALE) >= 128

    direction = args.direction
    chosen = OUT / "direction.json"
    if direction is None and chosen.is_file():
        direction = json.loads(chosen.read_text())["chosen"]  # decided by an earlier crop test
    if direction is None:
        height, width = label.shape
        best = max(((int(label[y:y + 1024, x:x + 2048].sum()), y, x) for y in range(0, height - 1024, 256) for x in range(0, width - 2048, 512)))
        _, y, x = best
        crop = OUT / "crop21.npy"
        np.save(crop, np.ascontiguousarray(volume[:, y:y + 1024, x:x + 2048]))
        ink, valid = label[y:y + 1024, x:x + 2048], mask[y:y + 1024, x:x + 2048]
        contrast = {}
        for name in ("forward", "reverse"):
            prob = predict(crop, OUT / f"crop_{name}.tif", name == "reverse")
            np.save(OUT / f"prob_{name}_crop.npy", prob)
            contrast[name] = {"on_ink": float(prob[ink & valid].mean()), "off_ink": float(prob[~ink & valid].mean())}
            contrast[name]["contrast"] = contrast[name]["on_ink"] - contrast[name]["off_ink"]
            print(f"[fiesta] crop y{y} x{x} {name}: {contrast[name]}", flush=True)
        direction = max(contrast, key=lambda k: contrast[k]["contrast"])
        (OUT / "direction.json").write_text(json.dumps({"chosen": direction, "crop": [y, x, 1024, 2048], "contrast": contrast}, indent=1))
    print(f"[fiesta] direction: {direction}", flush=True)
    if args.crop_only:
        return
    prob = predict(stack, OUT / "prob.tif", direction == "reverse")
    np.save(OUT / "prob.npy", prob)
    values = prob[mask]
    print(f"[fiesta] whole sheet {prob.shape} mean {values.mean():.3f} p99.5 {np.percentile(values, 99.5):.3f} on-ink {prob[label & mask].mean():.3f} off-ink {prob[~label & mask].mean():.3f}", flush=True)
    subprocess.run([sys.executable, str(REPO / "utils/viz_studio_257_final.py"), "--run", "scrollfiesta_p30m_figs", "--external", f"scrollfiesta_p30m={OUT / 'prob.npy'}"], check=True)


if __name__ == "__main__":
    main()
