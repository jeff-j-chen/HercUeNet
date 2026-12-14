"""Whole-sheet prediction of a HercUeNet checkpoint on the PHerc0257 prize sheet (alias 20261203130000), as the evaluation notebooks run it: the checkpoint's own
run config (config.json next to it), the flat depth-13 surface (window start 13 - (depth - 1) // 2 + offset, offset -1), the cached surface-anchor norm, utils.visualizer.predict_tiles
at eval stride 32; one value per output cell (16 px, or 8 px for the t8 arm), shown at full resolution (nearest).
   python3 -m utils.predict_hercuenet_257 models/runs/hercuenet257_d16_lines/epoch_3.pth [--out output/hercuenet_257/<run>_epoch_3] [--tta]
-> <out>/prob.npy (float32 [3881, 13661], 0 outside the papyrus mask), <out>/meta.json"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ALIAS = "20261203130000"
FLAT_DEPTH = 13
OFFSET = -1


def build_config(checkpoint: Path, offset: int, alias: str):
    import torch
    from utils.config import Config, ScrollConfig, resolve_run_config

    run, path = resolve_run_config(checkpoint)
    config = Config()
    for section in ("data", "model"):
        for name, value in run[section].items():
            if section == "data" and name == "scrolls":
                config.data.scrolls = [ScrollConfig(**item) for item in value]
            elif name != "probe_rois" and hasattr(getattr(config, section), name):
                setattr(getattr(config, section), name, value)
    config.model.compile_model = False
    config.tra.supcon = False
    config.tra.dann = False
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.data.eval_stride = 32
    config.data.surface_window_offset = offset
    config.data.surface_window_offset_by_scroll = {}
    config.data.zarr_path = str(REPO / "ves_zarrs2")
    return config, path


def predict(checkpoint: Path, tta: bool = False, limit: int = 0, offset: int | None = None, alias: str = ALIAS, head: int | None = None) -> tuple["np.ndarray", dict]:
    import cv2
    import numpy as np
    import torch
    import zarr
    from PIL import Image

    from utils.chunk_cache import WindowVolume
    from utils.model import create_model
    from utils.norm import UNIFIED_CACHE_PATH, load_cached_norm
    from utils.visualizer import TensorboardVisualizer, predict_tiles

    config, config_path = build_config(checkpoint, OFFSET, alias)
    if offset is None:  # the offset the run trained the sheet at
        run, _ = __import__("utils.config", fromlist=["resolve_run_config"]).resolve_run_config(checkpoint)
        offset = int(run["data"].get("surface_window_offset_by_scroll", {}).get(alias, OFFSET))
    config.data.surface_window_offset = offset
    model, count = create_model(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state.get("state_dict", state))
    state = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in state.items() if not k.startswith(("supcon_head.", "domain_head."))}
    model.load_state_dict(state, strict=True)
    if head is not None:  # dual-head runs: which head answers
        model.divdis_output_head.fill_(int(head))
    model.to(config.device).eval()

    depth = int(config.data.depth)
    source = zarr.open(str(REPO / "ves_zarrs2" / f"{alias}.zarr"), mode="r")
    with Image.open(REPO / "masks" / f"{alias}.png") as image:
        mask = np.asarray(image.convert("L")) > 0
    height, width = mask.shape
    surface_depth = np.load(REPO / "surface_labels" / alias / "depth.npy")
    surface_confidence = np.load(REPO / "surface_labels" / alias / "confidence.npy")
    valid = surface_depth[(surface_depth != 255) & mask]
    start = int(np.median(valid)) - (depth - 1) // 2 + offset
    volume = WindowVolume(source, start, start + depth)
    norm = load_cached_norm(alias, UNIFIED_CACHE_PATH, mode=str(config.data.norm_mode))
    coords = TensorboardVisualizer._gen_tile_coords(
        types.SimpleNamespace(c=config), (config.data.d_start, config.data.d_end), (0, height), (0, width), mask, z_step=depth)
    if limit:
        coords = coords[len(coords) // 2:len(coords) // 2 + limit]  # smoke test: a few hundred windows
    began = time.time()
    cells = predict_tiles(config, model, volume, mask, coords, (0, height), (0, width), config.data.d_start, alias, *norm, tta=tta,
                          surface_depth_map=surface_depth, surface_confidence_map=surface_confidence, surface_depth_offset=offset, cue_map=None)
    cells = np.asarray(cells[0] if isinstance(cells, tuple) else cells, dtype=np.float32)
    cell = int(config.model.multitile_subtile)
    full = np.zeros((height, width), np.float32)
    up = np.kron(cells, np.ones((cell, cell), np.float32))
    rows, cols = min(height, up.shape[0]), min(width, up.shape[1])
    full[:rows, :cols] = up[:rows, :cols]
    full = np.nan_to_num(full, nan=0.0)  # cells no window covered
    full[~mask] = 0
    meta = {"checkpoint": str(checkpoint), "config": str(config_path), "parameters": int(count), "depth": depth, "window": [start, start + depth],
            "cell_px": cell, "offset": offset, "alias": alias, "head": head, "tta": tta, "seconds": round(time.time() - began, 1)}
    return full, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--offset", type=int, default=None, help="window offset (default: the one the run trained the sheet at)")
    ap.add_argument("--alias", default=ALIAS, help="surface/norm id of the sheet (20261203130001 = the detected-surface alias)")
    ap.add_argument("--head", type=int, default=None, help="dual-head runs: output head (0 = rest-of-scrolls head, 1 = the 257 head)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: predict this many windows only")
    args = ap.parse_args()
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import numpy as np

    checkpoint = args.checkpoint.resolve()
    out = args.out or REPO / "output" / "hercuenet_257" / f"{checkpoint.parent.name}_{checkpoint.stem}"
    out.mkdir(parents=True, exist_ok=True)
    prob, meta = predict(checkpoint, args.tta, args.limit, args.offset, args.alias, args.head)
    np.save(out / "prob.npy", prob)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[predict] {checkpoint.parent.name}/{checkpoint.name}: {prob.shape}, mean {prob[prob > 0].mean():.3f}, {meta['seconds']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
