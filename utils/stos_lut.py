"""CDF-match (histogram-match) the 9.362 um PHerc0257 CT to the scrolls stos was trained on.
Both sides are histograms of PAPYRUS-SURFACE voxels (not whole chunks, whose air fraction differs from scroll to scroll): ours = the surface layer of the prize-sheet render
(planes16_front.npy[8], inside the sheet mask), reference = the CT value at the labelled (ink + no_ink seed) points of each stos training scroll (utils/stos_ref_hist.py).
A 256-entry LUT maps our uint8 value (1..255; 0 stays 0 = outside the scan mask) to the reference quantile of the same mid-rank.
   python3 utils/stos_lut.py        -> _ves_tmp/stos/lut_<name>.npy (uint8[256]) for: id, 1667, 0139, paris4, pool (manifest-weighted 6 scrolls), pool2 (1667+0139), and lut_summary.txt"""
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent

import cv2
import numpy as np

ROOT = REPO / "_ves_tmp" / "stos"
QS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def midrank(hist: np.ndarray) -> np.ndarray:
    nz = hist.astype(np.float64).copy()
    nz[0] = 0
    cum = np.cumsum(nz) / nz.sum()
    return cum - nz / nz.sum() / 2


def quantiles(hist: np.ndarray) -> list[int]:
    nz = hist.astype(np.float64).copy()
    nz[0] = 0
    cum = np.cumsum(nz) / nz.sum()
    return [int(np.searchsorted(cum, q)) for q in QS]


def make_lut(ours: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ours_rank, ref_rank = midrank(ours), midrank(ref)
    present = ours > 0
    present[0] = False
    values = np.arange(256, dtype=np.float64)
    refv = values[ref > 0]
    lut = np.arange(256, dtype=np.float64)
    # interpolate the reference quantile function at our mid-ranks; values we never saw are interpolated between neighbours
    target = np.interp(ours_rank[present], ref_rank[ref > 0], refv)
    lut[present] = target
    seen_values = values[present]
    lut[1:] = np.interp(values[1:], seen_values, lut[present])
    lut = np.maximum.accumulate(np.clip(np.rint(lut), 1, 255))
    lut[0] = 0
    return lut.astype(np.uint8)


def main() -> None:
    mask = cv2.imread(str(REPO / "masks/extras/prizesheet_12_3_flatboi.png"), cv2.IMREAD_GRAYSCALE) > 0
    planes = np.load(REPO / "output/prize_prizesheet_12_3_flatboi/planes16_front.npy", mmap_mode="r")
    ours = np.bincount(np.asarray(planes[8])[mask], minlength=256).astype(np.int64)
    ref = np.load(ROOT / "ref_hist.npz")
    weights = {m["scroll"]: m["weight"] for m in json.loads((ROOT / "data" / "manifest.json").read_text())}
    surface = {k.removesuffix("_surface"): ref[k].astype(np.float64) for k in ref.files if k.endswith("_surface")}
    norm = {k: v / v.sum() for k, v in surface.items()}
    pooled = sum(weights[k] * norm[k] for k in norm)
    pooled2 = norm["PHerc1667"] + norm["PHerc0139"]
    chunk = {k: ref[k].astype(np.float64) / ref[k].astype(np.float64)[1:].sum() for k in ref.files if not k.endswith(("_surface", "_surface_ink", "_chunks"))}
    ours_chunk = np.load(ROOT / "our_hist_chunks.npy")
    chunk_pool2 = chunk["PHerc1667"] + chunk["PHerc0139"]
    targets = {"1667": norm["PHerc1667"], "0139": norm["PHerc0139"], "paris4": norm["PHercParis4"], "500p2": norm["PHerc0500P2"], "814": norm["PHerc0814"], "9b": norm["PHerc0009B"], "pool": pooled, "pool2": pooled2}
    lines = [f"{'ours (surface, raw)':26s} q{QS} = {quantiles(ours)}"]
    np.save(ROOT / "lut_id.npy", np.arange(256, dtype=np.uint8))
    chunk_targets = {"chunk1667": chunk["PHerc1667"], "chunkpool2": chunk_pool2}
    for name, target in {**targets, **chunk_targets}.items():
        lut = make_lut(ours_chunk if name.startswith("chunk") else ours, target * 1e9)
        np.save(ROOT / f"lut_{name}.npy", lut)
        matched = np.bincount(lut[np.arange(256)], weights=ours_chunk if name.startswith("chunk") else ours, minlength=256)
        lines.append(f"{'ours -> ' + name:26s} matched q = {quantiles(matched)}   target q = {quantiles(target * 1e9)}   lut[40,70,110,150,190] = {lut[[40, 70, 110, 150, 190]].tolist()}")
    text = "\n".join(lines)
    print(text)
    (ROOT / "lut_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
