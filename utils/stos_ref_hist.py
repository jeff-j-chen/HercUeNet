"""Reference intensity histograms of the scrolls stos was trained on, for CDF-matching the 9 um PHerc0257 CT to them.
Per scroll: N random labelled scribbles (ink and no_ink, seeds), the 128^3 level-0 chunk around the scribble's middle point; histogram of the non-zero (inside the scan mask) voxels.
   python3 utils/stos_ref_hist.py [--per-scroll 150]
-> _ves_tmp/stos/ref_hist.npz  (<scroll>: int64[256] counts, <scroll>_chunks: number of chunks) and ref_chunks/<scroll>.npy (uint8 [n,128,128,128], first 24 chunks, for figures)"""
import argparse
import sys
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import numpy as np
import pyarrow.parquet as pq
import urllib3

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "_ves_tmp" / "stos"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scroll", type=int, default=150)
    args = ap.parse_args()
    manifest = {m["scroll"]: m for m in json.loads((ROOT / "data" / "manifest.json").read_text())}
    table = pq.read_table(ROOT / "data" / "stos_ink_labels.parquet", columns=["scroll", "label", "grown", "points_zyx"])
    scrolls = np.array(table["scroll"].to_pylist())
    grown = table["grown"].to_numpy(zero_copy_only=False)
    labels = np.array(table["label"].to_pylist())
    col = table["points_zyx"].combine_chunks()
    offsets = col.offsets.to_numpy().astype(np.int64)
    flat = col.values.values.to_numpy(zero_copy_only=False).reshape(-1, 3).astype(np.float64)
    row_of_point = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    http = urllib3.PoolManager(num_pools=4, maxsize=32, retries=False)
    rng = np.random.default_rng(0)
    hists, extra = {}, {}
    (ROOT / "ref_chunks").mkdir(exist_ok=True)
    for name, entry in manifest.items():
        rows = np.flatnonzero((scrolls == name) & ~grown & np.isin(labels, ["ink", "no_ink"]))
        rows = rng.choice(rows, size=min(args.per_scroll, len(rows)), replace=False)
        chunks = set()
        for r in rows:
            p = flat[(offsets[r] + offsets[r + 1]) // 2]
            chunks.add(tuple((p // 128).astype(int).tolist()))
        chunks = sorted(chunks)
        base = entry["volume"] + "/0"

        def get(c):
            for _ in range(3):
                r = http.request("GET", f"{base}/{c[0]}/{c[1]}/{c[2]}", timeout=60.0)
                if r.status == 200 and len(r.data) == 128 ** 3:
                    return np.frombuffer(r.data, np.uint8).reshape(128, 128, 128)
                if r.status == 404:
                    return None
            return None

        with ThreadPoolExecutor(16) as pool:
            got = list(pool.map(get, chunks))
        kept = [c for c, a in zip(chunks, got) if a is not None]
        arrays = [a for a in got if a is not None]
        hist = np.zeros(256, np.int64)
        for a in arrays:
            hist += np.bincount(a.ravel(), minlength=256)
        hists[name] = hist
        # values at the labelled (papyrus-surface) points that fall inside the fetched chunks
        sel = (scrolls[row_of_point] == name) & ~grown[row_of_point] & np.isin(labels[row_of_point], ["ink", "no_ink"])
        pts = np.rint(flat[sel]).astype(np.int64)
        is_ink = labels[row_of_point][sel] == "ink"
        surf = np.zeros(256, np.int64)
        surf_ink = np.zeros(256, np.int64)
        key = {c: a for c, a in zip(kept, arrays)}
        ck = pts // 128
        for c, a in key.items():
            m = (ck[:, 0] == c[0]) & (ck[:, 1] == c[1]) & (ck[:, 2] == c[2])
            if m.any():
                loc = pts[m] - 128 * np.array(c)
                vals = a[loc[:, 0], loc[:, 1], loc[:, 2]]
                surf += np.bincount(vals, minlength=256)
                surf_ink += np.bincount(vals[is_ink[m]], minlength=256)
        hists[name + "_surface"] = surf
        hists[name + "_surface_ink"] = surf_ink
        extra[f"{name}_chunks"] = np.int64(len(arrays))
        np.save(ROOT / "ref_chunks" / f"{name}.npy", np.stack(arrays[:24]))
        nz = hist[1:]
        q = np.searchsorted(np.cumsum(nz) / nz.sum(), [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]) + 1
        sq = np.searchsorted(np.cumsum(surf[1:]) / max(surf[1:].sum(), 1), [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]) + 1
        print(f"{name}: surface points {surf.sum()} quantiles {sq.tolist()}")
        print(f"{name}: {len(arrays)} chunks, nonzero {nz.sum() / hist.sum():.2f}, quantiles 5/25/50/75/95/99 = {q.tolist()}", flush=True)
    np.savez(ROOT / "ref_hist.npz", **hists, **extra)


if __name__ == "__main__":
    main()
