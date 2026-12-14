"""Ensemble inference on the hand-labelled PHerc0257 HerculeX (hx6) tiles: the three "soft" models (standard recipes, no cranked settings) read every tile that has a
drawing in dilated_inklabels/r<row>_c<col>.png and are combined like ensemble_eval.ipynb does.

  Studio    models/studio/only257_final_test_s500/step_000500.safetensors            (standard recipe, prize sheet + tiles, no holdout)
  Reader V4 reader-v3/runs/only257_final_readerv4_s1000/ckpt_001000.pth             (standard recipe, left 25% of the prize sheet held out)
  v8-in     nader-fork/runs/v8in_only_257_final_4ep/runs/*/checkpoints/trained-epoch0.ckpt   (= epoch 1; left 25% held out)

Each tile is rendered from the level-0 CT with a 6-grid-cell margin (cropped afterwards, no seams) as a transient 28-layer zarr, and every model reads the planes
it reads everywhere else (Studio zarr[5:21], reader the central 17, v8-in the central 24). Raw maps are kept (float16) so any other combination can be made later.
Combination: each model's map is stretched p1 -> 0 / p99.5 -> 1 (reader-v4 p60 -> 0 and p99 -> 1, v8-in p50 -> 0) over the papyrus of ALL tiles together (so tiles stay comparable); then
  zscore   mean of the z-scored shown maps (primary)        rank   mean of the shown maps' ranks (empirical CDF)        product   product of the plain p1-p99.5 maps
-> output/ensemble_257_labelled/{zscore,rank,product}/<tile>.png (each shown from its p1 to p99.5 over all tiles, white = ink),
   overlay_zscore_a70/<tile>.png (max of 8 CT layers, clipped 0..200, with the z-score composite at 70% opacity: draw on this one), models/<name>/<tile>.png
   (raw probability x 255), raw/<tile>_<model>.npy, grid2x2/<tile>.png (the standard figure: studio | reader-v4 / v8-in | z-score mean with the drawing in 50% red).
   python3 utils/ensemble_257_labelled.py [--tiles r330_c22656 ...]     (restartable: finished tiles are kept)"""
import argparse
import glob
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
import zarr

from utils import hx6_labels, predict_models
from utils.studio_257_hx6 import STEP, render_block

STUDIO = REPO / "models/studio/only257_final_test_s500/step_000500.safetensors"
READER = REPO / "reader-v3/runs/only257_final_readerv4_s1000/ckpt_001000.pth"
V8IN = str(REPO / "nader-fork/runs/v8in_only_257_final_4ep/runs/*/checkpoints/trained-epoch0.ckpt")
OUT = REPO / "output" / "ensemble_257_labelled"
WORK = REPO / "_ves_tmp" / "hx6_tile_zarrs"
MARGIN = 6
MODELS = ("studio", "reader", "v8in")
FLOOR = {"studio": 1.0, "reader": 60.0, "v8in": 50.0}  # percentile of the shown map that becomes 0 (reader p60, v8-in p50, as utils/grid_257_tile.py)
HIGH = {"studio": 99.5, "reader": 99.0, "v8in": 99.5}  # reader-v4 is a relative score: always p60-p99
STRETCH = (1.0, 99.5)


def predict_tile(name, grids, gh, gw, http):
    r0, r1, c0, c1 = hx6_labels.tile_geometry(name, gh, gw)
    a0, a1, b0, b1 = max(0, r0 - MARGIN), min(gh - 1, r1 + MARGIN), max(0, c0 - MARGIN), min(gw - 1, c1 + MARGIN)
    volume = render_block(grids, a0, a1, b0, b1, http, layers=28)
    if volume is None:
        raise RuntimeError(f"{name}: no surface")
    ys, xs = slice((r0 - a0) * STEP, (r1 - a0) * STEP), slice((c0 - b0) * STEP, (c1 - b0) * STEP)
    path = WORK / f"{name}.zarr"
    shutil.rmtree(path, ignore_errors=True)
    store = zarr.open_array(str(path), mode="w", shape=volume.shape, chunks=(28, 512, 512), dtype=np.uint8, compressor=None)
    store[:] = volume
    out = {"mask": (volume[5:21, ys, xs] > 0).any(0), "ct": volume[9:17, ys, xs].max(0)}
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        np.save(f"{tmp}/planes16.npy", np.ascontiguousarray(volume[5:21]))
        subprocess.run([str(REPO / ".venv-studio/bin/python"), str(REPO / "utils/predict_studio.py"), "--input", f"{tmp}/planes16.npy", "--output", f"{tmp}/prob.npy",
                        "--checkpoint", str(STUDIO), "--batch-size", "16"], check=True)
        out["studio"] = np.load(f"{tmp}/prob.npy")[ys, xs]
        out["reader"] = predict_models.predict_reader(path, READER, Path(tmp) / "reader.tif")[ys, xs]
        out["v8in"] = predict_models.predict_v8in(path, V8IN, Path(tmp) / "v8in")[ys, xs]
    shutil.rmtree(predict_models.LOCAL_ZARR_DIR / path.name, ignore_errors=True)
    shutil.rmtree(path, ignore_errors=True)
    shape = out["mask"].shape
    for model in MODELS:
        if out[model].shape != shape:
            raise RuntimeError(f"{name}: {model} map {out[model].shape} differs from the tile {shape}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", nargs="*", default=None, help="default: every tile with a drawing in dilated_inklabels/")
    args = ap.parse_args()
    for path in (STUDIO, READER):
        if not path.is_file():
            raise SystemExit(f"missing checkpoint {path}")
    if not glob.glob(V8IN):
        raise SystemExit(f"missing checkpoint {V8IN}")
    tiles = args.tiles or hx6_labels.drawn_tiles()
    WORK.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    gh, gw = hx6_labels.grid_shape()
    grids = [tifffile.imread(str(hx6_labels.SHEET / f"{k}.tif")) for k in ("x", "y", "z", "nx", "ny", "nz")]
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    print(f"[ensemble] {len(tiles)} tiles", flush=True)

    # phase A: the three models on every tile (restartable)
    for number, name in enumerate(tiles, 1):
        if all((OUT / "raw" / f"{name}_{m}.npy").is_file() for m in (*MODELS, "mask", "ct")):
            continue
        start = time.time()
        out = predict_tile(name, grids, gh, gw, http)
        for key in (*MODELS, "mask", "ct"):
            array = out[key].astype(np.float16) if key in MODELS else out[key]
            np.save(OUT / "raw" / f"{name}_{key}.npy.tmp.npy", array)
            (OUT / "raw" / f"{name}_{key}.npy.tmp.npy").rename(OUT / "raw" / f"{name}_{key}.npy")
        print(f"[{number}/{len(tiles)}] {name} {out['mask'].shape} " + " ".join(f"{m} {out[m][out['mask']].mean():.3f}" for m in MODELS) + f" {time.time() - start:.0f}s", flush=True)

    # phase B: global stretch over the papyrus of all tiles, then the composites
    raws = {name: {k: np.load(OUT / "raw" / f"{name}_{k}.npy") for k in (*MODELS, "mask")} for name in tiles}
    sample = {m: np.concatenate([raws[n][m][raws[n]["mask"]][::7].astype(np.float32) for n in tiles]) for m in MODELS}
    low = {m: np.percentile(sample[m], (FLOOR[m], HIGH[m])) for m in MODELS}
    plain_low = {m: np.percentile(sample[m], (STRETCH[0], HIGH[m])) for m in MODELS}

    def plain(m, x):
        return np.clip((x - plain_low[m][0]) / max(float(plain_low[m][1] - plain_low[m][0]), 1e-6), 0, 1)

    def shown(m, x):
        return np.clip((x - low[m][0]) / max(float(low[m][1] - low[m][0]), 1e-6), 0, 1)

    shown_sample = {m: shown(m, sample[m]) for m in MODELS}
    z_stats = {m: (float(shown_sample[m].mean()), max(float(shown_sample[m].std()), 1e-6)) for m in MODELS}
    cdf = {m: np.sort(shown_sample[m]) for m in MODELS}

    def composites(raw):
        sh = {m: shown(m, raw[m].astype(np.float32)) for m in MODELS}
        pl = {m: plain(m, raw[m].astype(np.float32)) for m in MODELS}
        z = np.mean([(sh[m] - z_stats[m][0]) / z_stats[m][1] for m in MODELS], axis=0)
        rank = np.mean([np.interp(sh[m], cdf[m], np.linspace(0, 1, len(cdf[m]))) for m in MODELS], axis=0)
        product = np.prod([pl[m] for m in MODELS], axis=0)
        return {"zscore": z, "rank": rank, "product": product}

    shown_range = {}
    for kind in ("zscore", "rank", "product"):
        values = np.concatenate([composites({m: raws[n][m][::7, ::7] for m in MODELS})[kind][raws[n]["mask"][::7, ::7]] for n in tiles])
        shown_range[kind] = np.percentile(values, STRETCH)
    for sub in ("zscore", "rank", "product", "overlay_zscore_a70", *(f"models/{m}" for m in MODELS)):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    for name in tiles:
        raw, mask = raws[name], raws[name]["mask"]
        ct = np.clip(np.load(OUT / "raw" / f"{name}_ct.npy").astype(np.float32), 0, 200) / 200 * 255
        made = composites(raw)
        for kind, value in made.items():
            lo, hi = shown_range[kind]
            image = np.where(mask, np.rint(np.clip((value - lo) / max(float(hi - lo), 1e-6), 0, 1) * 255), 0).astype(np.uint8)
            cv2.imwrite(str(OUT / kind / f"{name}.png"), image)
            if kind == "zscore":
                overlay = np.rint(0.3 * ct + 0.7 * image).astype(np.uint8)
                overlay[~mask] = 0
                cv2.imwrite(str(OUT / "overlay_zscore_a70" / f"{name}.png"), overlay)
        for m in MODELS:
            cv2.imwrite(str(OUT / "models" / m / f"{name}.png"), np.where(mask, np.rint(raw[m].astype(np.float32) * 255), 0).astype(np.uint8))
    from utils import grid_257_tile

    for name in tiles:  # the standard 2x2 figure (studio | reader-v4 / v8-in | z-score mean + the hand drawing in red), per-tile stretches
        grid_257_tile.make_grid(name)
    (OUT / "README.txt").write_text(__doc__ + "\n\nstretch (low, high) per model, over all tiles: "
                                    + ", ".join(f"{m} {low[m][0]:.3f}..{low[m][1]:.3f}" for m in MODELS) + "\n")
    print(f"[ensemble] {len(tiles)} tiles -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
