"""Mirror the level-0 chunks of the PHerc0257 9.362 um CT that lie near the prize sheet (and optionally the labelled hx6 tiles) into a local raw zarr v2
(uncompressed, "/" separators: exactly the layout stos' data.py reads natively via try_open_raw_zarr).
   python3 utils/stos_mirror_chunks.py [--margin-chunks 1] [--tiles] [--workers 64]
-> _ves_tmp/stos/vol257/0/<z>/<y>/<x> (+ .zarray). Missing / all-zero chunks are skipped (read as fill 0). Restartable."""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import numpy as np
import tifffile
import urllib3

REPO = Path(__file__).resolve().parent.parent
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0"
OUT = REPO / "_ves_tmp" / "stos" / "vol257"
ZARRAY = {"shape": [18872, 8388, 8388], "chunks": [128, 128, 128], "dtype": "|u1", "fill_value": 0, "order": "C", "filters": None,
          "dimension_separator": "/", "compressor": None, "zarr_format": 2}


def points_zyx(mesh: Path):
    x, y, z = (tifffile.imread(str(mesh / f"{k}.tif")).astype(np.float64) for k in "xyz")
    valid = (x > 0) & (y > 0) & (z > 0)
    return np.stack([z[valid], y[valid], x[valid]], 1)


def tile_points(tiles_json: Path, hx6: Path):
    grids = [tifffile.imread(str(hx6 / f"{k}.tif")) for k in "xyz"]
    out = []
    for tile in json.loads(tiles_json.read_text()):
        r0, r1, c0, c1 = tile["crop_cells"]
        block = [np.asarray(g[r0:r1 + 1, c0:c1 + 1], np.float64) for g in grids]
        valid = (block[0] > 0) & (block[1] > 0) & (block[2] > 0)
        out.append(np.stack([block[2][valid], block[1][valid], block[0][valid]], 1))
    return np.concatenate(out)


def chunk_set(points: np.ndarray, margin: int) -> set:
    base = np.unique(np.floor(points / 128).astype(np.int64), axis=0)
    shape = np.array([18872, 8388, 8388]) // 128 + 1
    chunks = set()
    for dz in range(-margin, margin + 1):
        for dy in range(-margin, margin + 1):
            for dx in range(-margin, margin + 1):
                shifted = base + [dz, dy, dx]
                shifted = shifted[(shifted >= 0).all(1) & (shifted < shape).all(1)]
                chunks.update(map(tuple, shifted.tolist()))
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin-chunks", type=int, default=1)
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    (OUT / "0").mkdir(parents=True, exist_ok=True)
    (OUT / "0" / ".zarray").write_text(json.dumps(ZARRAY, indent=1))
    points = [points_zyx(REPO / "tifxyz" / "prizesheet_12_3_flatboi")]
    if args.tiles:
        points.append(tile_points(REPO / "output" / "hx6_257_labelled" / "tiles.json", REPO / "_ves_tmp" / "hx6_0257" / "tifxyz"))
    need = sorted(chunk_set(np.concatenate(points), args.margin_chunks))
    todo = [c for c in need if not (OUT / "0" / str(c[0]) / str(c[1]) / str(c[2])).is_file() and not (OUT / "0" / str(c[0]) / str(c[1]) / f"{c[2]}.missing").is_file()]
    print(f"{len(need)} chunks needed, {len(todo)} to fetch ({len(todo) * 2 / 1024:.1f} GB)", flush=True)
    http = urllib3.PoolManager(num_pools=4, maxsize=args.workers, retries=False)

    def fetch(c):
        folder = OUT / "0" / str(c[0]) / str(c[1])
        for attempt in range(4):
            try:
                r = http.request("GET", f"{BASE}/{c[0]}/{c[1]}/{c[2]}", timeout=60.0)
                if r.status == 200 and len(r.data) == 128 ** 3:
                    folder.mkdir(parents=True, exist_ok=True)
                    tmp = folder / f"{c[2]}.tmp"
                    tmp.write_bytes(r.data)
                    tmp.rename(folder / str(c[2]))
                    return True
                if r.status == 404:
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / f"{c[2]}.missing").touch()
                    return False
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"chunk {c} failed")

    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(fetch, todo), 1):
            if i % 200 == 0:
                print(f"  {i}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
