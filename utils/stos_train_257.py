"""Fine-tune stos (scrollprize/stos, 3D ink U-Net) on PHerc0257 9.362 um from our 3D labels (utils/stos_make_labels.py), with the official trainer (vesuvius.ink_detection.stos.train).
What is added around it:
  * --upsample U (default 4): the model sees the 9.362 um CT trilinearly upsampled U x (2.34 um at U = 4, the scale of the scrolls stos was trained on); the trainer's random zoom
    range (0.7, 1.4) is scaled by 1/U, so the training crops are resampled from the native volume exactly like the inference windows of utils/stos_prize.py.
  * --lut: the CDF-match LUT (uint8[256], utils/stos_lut.py) applied to every raw voxel the trainer reads (crops and the papyrus-threshold voxel reads).
  * the local raw zarr mirror (_ves_tmp/stos/vol257) is read natively by stos' RawZarrVolume; vc_reader is stubbed (_ves_tmp/stos/shim).
Everything else is the trainer's own CLI (after "--"):
   _ves_tmp/stos/venv/bin/python utils/stos_train_257.py --labels _ves_tmp/stos/labels_257_holdout.parquet --lut _ves_tmp/stos/lut_id.npy -- \\
       --run _ves_tmp/stos/runs/NAME --init-from _ves_tmp/stos/ckpt/stos-25.57m-linear-fs4.pt --updates 1500 --learning-rate 5e-5 ..."""
import argparse
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "_ves_tmp" / "stos"
sys.path.insert(0, str(ROOT / "shim"))
sys.path.insert(0, str(REPO / "_ves_tmp" / "villa_stos" / "vesuvius" / "src"))

import numpy as np

import vesuvius.ink_detection.stos.data as data
import vesuvius.ink_detection.stos.train as train


def patch_lut(lut: np.ndarray) -> None:
    original_bbox, original_voxels = data.RawZarrVolume.read_bbox_into, data.RawZarrVolume.read_voxels

    def read_bbox_into(self, bbox, out_DHW):
        original_bbox(self, bbox, out_DHW)
        np.take(lut, out_DHW, out=out_DHW)

    def read_voxels(self, gz_K, gy_K, gx_K):
        return lut[original_voxels(self, gz_K, gy_K, gx_K)]

    data.RawZarrVolume.read_bbox_into = read_bbox_into
    data.RawZarrVolume.read_voxels = read_voxels


def patch_spacing(spacing: float) -> None:
    """stos conditions its FiLM norm layers on the voxel spacing (log2) but the trainer never passes it (spacing 1 = 2.4 um); pass a constant one instead (model.forward default)."""
    import torch

    original = train.stos.forward

    def forward(self, ct_VDHW, valid_VDHW, spacing_V=None):
        if spacing_V is None:
            spacing_V = torch.full((ct_VDHW.shape[0],), spacing, dtype=torch.float64, device=ct_VDHW.device)
        return original(self, ct_VDHW, valid_VDHW, spacing_V)

    train.stos.forward = forward


def main() -> None:
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--lut", type=Path, default=ROOT / "lut_id.npy")
    ap.add_argument("--upsample", type=float, default=4.0)
    ap.add_argument("--spacing", type=float, default=None, help="constant FiLM spacing input (voxel size of the model's input in units of 2.4 um); default: the trainer's 1.0")
    ap.add_argument("--volume", default=str(ROOT / "vol257"))
    own, rest = ap.parse_known_args()
    rest = [a for a in rest if a != "--"]
    lut = np.load(own.lut).astype(np.uint8)
    assert lut[0] == 0 and (lut[1:] >= 1).all(), "the LUT must keep 0 (outside the scan) and map every other value to >= 1"
    patch_lut(lut)
    if own.spacing is not None:
        patch_spacing(own.spacing)
    data.ZOOM_RANGE = (0.7 / own.upsample, 1.4 / own.upsample)
    print(f"[stos-train] upsample {own.upsample}, spacing {own.spacing}, zoom range {data.ZOOM_RANGE}, lut {own.lut.name}", flush=True)
    train.main(["--volume", own.volume, "--labels", own.labels, "--scroll", "PHerc0257", *rest])


if __name__ == "__main__":
    main()
