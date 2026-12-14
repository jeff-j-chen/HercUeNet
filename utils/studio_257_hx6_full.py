"""Stream the fine-tuned Studio checkpoint through the whole PHerc0257 HerculeX sheet (hx6) in tiles (utils/studio_257_hx6.py render + predict).
Tiles are ROW_CHUNK x BLOCK_COLS grid cells (16 px each); each is rendered/predicted with a MARGIN of extra cells and cropped, so the Hann blend has no seams.
Per tile: prob/<tile>.png (probability x 255, unstretched) and overlay_a70/<tile>.png (max of 8 CT layers around the surface, planes16[4:12], clipped 0..200,
with the probability blended on top at 70% opacity). Tiles with no surface are skipped; existing tiles are kept (restartable); aborts when the disk is nearly full.
   python3 utils/studio_257_hx6_full.py [--checkpoint ...] [--alpha 0.7] [--cols 0 62991] [--labelled]
-> output/studio_257_hx6_full/<run>_<step>/{prob,overlay_a70}/r<r0>_c<c0>.png   (tile origin px = (r0*16, c0*16) in the 21040 x 1007856 sheet)"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import urllib3
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
import tifffile

from utils.studio_257_hx6 import SHEET, STEP, render_block

ROW_CHUNK, BLOCK_COLS, MARGIN = 330, 128, 6
MIN_FREE_GB = 80


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(REPO / "models/studio/mix28_257_boot/step_000500.safetensors"))
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--cols", type=int, nargs=2, default=None, help="grid column range (default: the whole sheet)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--labelled", action="store_true", help="only the tiles with a hand drawing in dilated_inklabels/r<row>_c<col>.png")
    args = ap.parse_args()
    ckpt = Path(args.checkpoint)
    tag = f"overlay_a{round(args.alpha * 100)}"
    out = REPO / "output" / "studio_257_hx6_full" / f"{ckpt.parent.name}_{ckpt.stem}"
    for sub in ("prob", tag):
        (out / sub).mkdir(parents=True, exist_ok=True)
    grids = [tifffile.imread(str(SHEET / f"{k}.tif")) for k in ("x", "y", "z", "nx", "ny", "nz")]
    gh, gw = grids[0].shape
    valid = (grids[0] > 0) & (grids[1] > 0) & (grids[2] > 0)
    c_lo, c_hi = args.cols or (0, gw - 1)
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    tiles = [(r, c) for c in range(c_lo, c_hi, BLOCK_COLS) for r in range(0, gh - 1, ROW_CHUNK)]
    if args.labelled:
        drawn = {p.stem for p in (REPO / "dilated_inklabels").glob("r*_c*.png")}
        tiles = [(r, c) for r, c in tiles if f"r{r}_c{c}" in drawn]
        print(f"[labelled] {len(tiles)} drawn tiles", flush=True)
    area = {(r, c): int(valid[r:min(r + ROW_CHUNK, gh - 1), c:min(c + BLOCK_COLS, c_hi)].sum()) for r, c in tiles}
    tiles.sort(key=lambda t: -area[t])  # most sheet area first
    started, done = time.time(), 0
    for n, (r0, c0) in enumerate(tiles):
        r1, c1 = min(r0 + ROW_CHUNK, gh - 1), min(c0 + BLOCK_COLS, c_hi)
        name = f"r{r0}_c{c0}.png"
        if (out / "prob" / name).is_file() and (out / tag / name).is_file():
            continue
        if valid[r0:r1, c0:c1].mean() < 0.005:
            continue
        free_gb = shutil.disk_usage(out).free / 1e9
        if free_gb < MIN_FREE_GB:
            raise SystemExit(f"[abort] only {free_gb:.0f} GB free on the volume (< {MIN_FREE_GB} GB); rerun later to resume")
        t0 = time.time()
        a0, a1, b0, b1 = max(0, r0 - MARGIN), min(gh - 1, r1 + MARGIN), max(0, c0 - MARGIN), min(gw - 1, c1 + MARGIN)
        planes = render_block(grids, a0, a1, b0, b1, http)
        if planes is None:
            continue
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            np.save(f"{tmp}/planes16.npy", planes)
            subprocess.run([str(REPO / ".venv-studio/bin/python"), str(REPO / "utils/predict_studio.py"), "--input", f"{tmp}/planes16.npy",
                            "--output", f"{tmp}/prob.npy", "--checkpoint", str(ckpt), "--batch-size", str(args.batch_size)], check=True)
            prob = np.load(f"{tmp}/prob.npy")
        ys, xs = slice((r0 - a0) * STEP, (r1 - a0) * STEP), slice((c0 - b0) * STEP, (c1 - b0) * STEP)
        prob_u8 = np.rint(prob[ys, xs] * 255).astype(np.uint8)
        # CT display clip matches the Studio input range (0..200); the probability is not stretched
        ct = np.clip(planes[4:12, ys, xs].max(0).astype(np.float32), 0, 200) / 200 * 255
        overlay = np.rint((1 - args.alpha) * ct + args.alpha * prob_u8).astype(np.uint8)
        for sub, img in (("prob", prob_u8), (tag, overlay)):
            cv2.imwrite(str(out / sub / f"tmp_{name}"), img)
            (out / sub / f"tmp_{name}").rename(out / sub / name)
        done += 1
        print(f"[{n + 1}/{len(tiles)}] {name} {prob_u8.shape} mean {prob_u8.mean() / 255:.3f} {time.time() - t0:.0f}s "
              f"(elapsed {(time.time() - started) / 3600:.2f}h, {free_gb:.0f} GB free)", flush=True)
    print(f"[finished] {done} tiles written -> {out}", flush=True)


if __name__ == "__main__":
    main()
