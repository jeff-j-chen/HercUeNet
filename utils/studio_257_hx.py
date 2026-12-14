"""A fine-tuned Studio checkpoint on every PHerc0257 HerculeX sheet (ph257_hx_001..010 = aliases 20261202010001..10): 16 ascending planes around flat
depth 13 (zarr[5:21]), stride 64 + Hann, predicted by utils/predict_studio.py in .venv-studio.
-> output/studio_257_hx/<run>_<step>/<alias>_prob.npy (float32) and <alias>.png (probability x 255)
   python3 utils/studio_257_hx.py [--checkpoint models/studio/mix28_257_boot/step_000500.safetensors]"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
import cv2
import numpy as np
import zarr

REPO = Path(__file__).resolve().parent.parent
ALIASES = [f"2026120201{i:04d}" for i in range(1, 11)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(REPO / "models/studio/mix28_257_boot/step_000500.safetensors"))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    ckpt = Path(args.checkpoint)
    out = REPO / "output" / "studio_257_hx" / f"{ckpt.parent.name}_{ckpt.stem}"
    out.mkdir(parents=True, exist_ok=True)
    for alias in ALIASES:
        if (out / f"{alias}.png").is_file():
            continue
        start = time.time()
        planes = np.clip(np.asarray(zarr.open(str(REPO / "ves_zarrs2" / f"{alias}.zarr"), mode="r")[5:21]), 0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            np.save(f"{tmp}/planes16.npy", planes)
            subprocess.run([str(REPO / ".venv-studio/bin/python"), str(REPO / "utils/predict_studio.py"), "--input", f"{tmp}/planes16.npy",
                            "--output", f"{tmp}/prob.npy", "--checkpoint", str(ckpt), "--batch-size", str(args.batch_size)], check=True)
            prob = np.load(f"{tmp}/prob.npy")
        np.save(out / f"{alias}_prob.npy", prob)
        cv2.imwrite(str(out / f"{alias}.png"), np.rint(prob * 255).astype(np.uint8))
        print(f"[done] {alias} {prob.shape} mean {prob.mean():.3f} max {prob.max():.3f} {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
