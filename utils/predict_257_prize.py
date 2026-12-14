"""Run a reader (koine_machines, e.g. reader-v4) or v8-in checkpoint on the current PHerc0257 prize sheet (ves_zarrs2/prizesheet_12_3_flatboi.zarr).
   python3 utils/predict_257_prize.py reader reader-v3/runs/<run>/ckpt_001000.pth <name>
   python3 utils/predict_257_prize.py v8in "nader-fork/runs/<run>/runs/*/checkpoints/trained-epoch1.ckpt" <name>
-> output/prize_prizesheet_12_3_flatboi/<name>/prob.npy, float32 probability in [0, 1] at the render's pixel grid (cached; re-made when the checkpoint is newer)."""
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np

from utils import predict_models

SHEET = "prizesheet_12_3_flatboi"


def main() -> None:
    kind, checkpoint, name = sys.argv[1:4]
    zarr_path = REPO / "ves_zarrs2" / f"{SHEET}.zarr"
    out = REPO / "output" / f"prize_{SHEET}" / name
    out.mkdir(parents=True, exist_ok=True)
    if kind == "reader":
        prob = predict_models.predict_reader(zarr_path, checkpoint, out / "reader.tif")
    elif kind == "v8in":
        prob = predict_models.predict_v8in(zarr_path, checkpoint, out)
    else:
        raise SystemExit("kind: reader | v8in")
    np.save(out / "prob.npy", prob.astype(np.float32))
    print(f"[predict] {kind} {name}: {prob.shape} mean {prob.mean():.3f} p99.5 {np.percentile(prob, 99.5):.3f} -> {out / 'prob.npy'}")


if __name__ == "__main__":
    main()
