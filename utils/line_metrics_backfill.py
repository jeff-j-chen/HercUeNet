"""Write the saved line metrics (output/hercuenet_257/<arm>/metrics.json + lines.png) of finished runs into their TensorBoard dirs under the tags the trainer uses
(Line/s20261203130000/<region>/<metric>, Line/s20261203130000/map_with_bands), so old and new runs compare in one TensorBoard.
   python3 -m utils.line_metrics_backfill ARM [ARM ...] [--step 2]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--step", type=int, default=2, help="the trainer logs the last of 3 epochs as step 2")
    args = ap.parse_args()
    import cv2
    import numpy as np
    from torch.utils.tensorboard import SummaryWriter

    for arm in args.arms:
        folder = REPO / "output" / "hercuenet_257" / arm
        log = REPO / "runs" / f"hercuenet257_{arm}"
        if not (folder / "metrics.json").is_file() or not log.is_dir():
            print(f"[backfill] skip {arm}", flush=True)
            continue
        results = json.loads((folder / "metrics.json").read_text())
        writer = SummaryWriter(str(log))
        for region, values in results.items():
            for key, value in values.items():
                if isinstance(value, (int, float)) and np.isfinite(value):
                    writer.add_scalar(f"Line/s20261203130000/{region}/{key}", float(value), args.step)
        image = cv2.imread(str(folder / "lines.png"))
        if image is not None:
            small = cv2.resize(image, (image.shape[1] // 8, image.shape[0] // 8), interpolation=cv2.INTER_AREA)
            small = np.ascontiguousarray(np.rot90(small[..., ::-1], 2, axes=(0, 1)))
            writer.add_image("Line/s20261203130000/map_with_bands", small.transpose(2, 0, 1), args.step)
        writer.flush()
        writer.close()
        print(f"[backfill] {arm}: {sum(len(v) for v in results.values())} values -> {log}", flush=True)


if __name__ == "__main__":
    main()
