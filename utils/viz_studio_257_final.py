"""Predict Studio checkpoints on the current PHerc0257 prize sheet (prizesheet_12_3_flatboi render, 28-layer zarr, planes zarr[5:21]) and visualize them.

   python3 utils/viz_studio_257_final.py --run mix28_257_labels_s500 --steps 500
   python3 utils/viz_studio_257_final.py --run only257_labels_s500 --steps 250 500

Per checkpoint, in output/prize_prizesheet_12_3_flatboi/<run>/ (prob maps are cached per checkpoint and re-made when the checkpoint is newer):
  step_<n>_prob.npy                        float32 probability
  <sheet>_studio_<run>_step_<n>_white_on_black_p55.png   p55 -> p99.5 stretch inside the papyrus mask (as the earlier prize-sheet figures)
  <sheet>_studio_<run>_step_<n>_overlay_max8_a70.png     max of 8 CT layers (planes16[4:12], clip 0..200) under the UNSTRETCHED probability at 70% opacity
  <sheet>_studio_<run>_overview.png        all requested steps stacked, downscaled
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
import zarr
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None
SHEET = "prizesheet_12_3_flatboi"
ALPHA = 0.7


def planes_of(sheet_dir: Path) -> Path:
    path = sheet_dir / "planes16_front.npy"
    source = REPO / "ves_zarrs2" / f"{SHEET}.zarr"
    if not path.is_file() or path.stat().st_mtime < source.stat().st_mtime:
        planes = np.clip(np.asarray(zarr.open(str(source), mode="r")[5:21]), 0, 255).astype(np.uint8)
        np.save(path, planes)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder under models/studio")
    ap.add_argument("--steps", type=int, nargs="*", default=[])
    ap.add_argument("--external", nargs="*", default=[], help="name=path.npy of finished probability maps of the whole sheet (reader / v8-in), drawn like the Studio ones")
    ap.add_argument("--base", action="store_true", help="also predict the released base model for comparison")
    args = ap.parse_args()

    sheet_dir = REPO / "output" / f"prize_{SHEET}"
    out = sheet_dir / args.run
    out.mkdir(parents=True, exist_ok=True)
    planes_path = planes_of(sheet_dir)
    mask = cv2.imread(str(REPO / "masks" / "extras" / f"{SHEET}.png"), cv2.IMREAD_GRAYSCALE) > 0
    planes = np.load(planes_path, mmap_mode="r")
    ct = np.clip(np.asarray(planes[4:12]).max(0).astype(np.float32), 0, 200) / 200 * 255

    entries = [(f"step {s}", f"step_{s:06d}", REPO / "models" / "studio" / args.run / f"step_{s:06d}.safetensors") for s in args.steps]
    external = [tuple(item.split("=", 1)) for item in args.external]
    if args.base:
        entries.insert(0, ("released base", "base", REPO / "models" / "studio" / "studio-softloss-20261023-ema.safetensors"))
    panels = []
    entries += [(name, name, None) for name, _ in external]
    for label, stem, ckpt in entries:
        prob_path = (sheet_dir / "base_prob.npy") if stem == "base" else Path(dict(external)[stem]) if ckpt is None else out / f"{stem}_prob.npy"
        if ckpt is not None and (not prob_path.is_file() or prob_path.stat().st_mtime < ckpt.stat().st_mtime):
            subprocess.run([str(REPO / ".venv-studio/bin/python"), str(REPO / "utils/predict_studio.py"), "--input", str(planes_path),
                            "--output", str(prob_path), "--checkpoint", str(ckpt), "--batch-size", "16"], check=True)
        prob = np.load(prob_path).astype(np.float32)
        values = prob[mask]
        if "reader" in stem.lower():
            # Reader V4 outputs are relative scores, not probabilities: always shown stretched p60 -> 0, p99 -> 1 (both figures)
            low, high = np.percentile(values, (60, 99))
            prob = np.clip((prob - low) / max(float(high - low), 1e-9), 0, 1)
            wob = np.where(mask, np.rint(prob * 255), 0).astype(np.uint8)
            lo, hi = low, high
        else:
            lo, hi = np.percentile(values, (55, 99.5))
            wob = np.where(mask, np.rint(np.clip((prob - lo) / max(float(hi - lo), 1e-6), 0, 1) * 255), 0).astype(np.uint8)
        overlay = np.rint((1 - ALPHA) * ct + ALPHA * np.rint(np.clip(prob, 0, 1) * 255)).astype(np.uint8)
        overlay[~mask] = 0
        name = f"{SHEET}_studio_{args.run}_{stem}"
        cv2.imwrite(str(out / f"{name}_white_on_black_p55.png"), wob)
        cv2.imwrite(str(out / f"{name}_overlay_max8_a70.png"), overlay)
        print(f"[viz] {label}: mean {values.mean():.3f} p99.5 {hi:.3f} frac>0.5 {(values > 0.5).mean():.4f} -> {name}_*.png", flush=True)
        panels.append((label, wob))

    width = 2600
    scale = width / mask.shape[1]
    tiles = []
    for label, wob in panels:
        small = cv2.resize(wob, (width, int(mask.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        tile = Image.new("L", (width, small.shape[0] + 34), 255)
        ImageDraw.Draw(tile).text((8, 8), f"{args.run}  {label}  ({SHEET}, p55-p99.5)", fill=0)
        tile.paste(Image.fromarray(small), (0, 34))
        tiles.append(np.asarray(tile))
    cv2.imwrite(str(out / f"{SHEET}_studio_{args.run}_overview.png"), np.vstack(tiles))
    print(f"[viz] -> {out}")


if __name__ == "__main__":
    main()
