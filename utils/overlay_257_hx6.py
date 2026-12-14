"""Overlay a utils/studio_257_hx6.py prediction on the raw CT composite of the same region: max over 8 layers around the surface (planes16 index 4..11,
surface at 8), the unstretched probability (prob_u8, white on black) blended on top at 50% opacity.
   python3 utils/overlay_257_hx6.py --rows 380 685 --cols 12288 12416 [--checkpoint ...] [--alpha 0.5]
-> <run dir>/raw_max8.png and overlay_max8_a50.png next to prob_u8.npy"""
import argparse
import sys
import urllib3
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
import tifffile

from utils.studio_257_hx6 import SHEET, STEP, render_block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs=2, required=True)
    ap.add_argument("--cols", type=int, nargs=2, required=True)
    ap.add_argument("--checkpoint", default=str(REPO / "models/studio/mix28_257_boot/step_000500.safetensors"))
    ap.add_argument("--block-cols", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()
    (r0, r1), (c0, c1) = args.rows, args.cols
    ckpt = Path(args.checkpoint)
    out = REPO / "output" / "studio_257_hx6" / f"{ckpt.parent.name}_{ckpt.stem}" / f"r{r0}-{r1}_c{c0}-{c1}"
    prob = np.load(out / "prob_u8.npy", mmap_mode="r")
    grids = [tifffile.imread(str(SHEET / f"{k}.tif")) for k in ("x", "y", "z", "nx", "ny", "nz")]
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    raw = np.zeros(prob.shape, np.uint8)
    for b0 in range(c0, c1, args.block_cols):
        b1 = min(c1, b0 + args.block_cols)
        planes = render_block(grids, r0, r1, b0, b1, http)
        if planes is not None:
            raw[:, (b0 - c0) * STEP:(b1 - c0) * STEP] = planes[4:12].max(0)
    # CT display clip matches the Studio input range (0..200); the probability is not stretched
    ct = np.rint(np.clip(raw.astype(np.float32), 0, 200) / 200 * 255)
    overlay = np.rint((1 - args.alpha) * ct + args.alpha * np.asarray(prob, np.float32)).astype(np.uint8)
    cv2.imwrite(str(out / "raw_max8.png"), ct.astype(np.uint8))
    cv2.imwrite(str(out / f"overlay_max8_a{round(args.alpha * 100)}.png"), overlay)
    print(out)


if __name__ == "__main__":
    main()
