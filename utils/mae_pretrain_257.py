"""Continue the corpus MAE on PHerc0257: the prize sheet and the 19 hx6 tiles (no labels are read; the prize sheet's validation third is only CT).
Same engine and backbone as old/mae_pretrain_0175a.py (old/mae_pretrain_nnunet.py: early 2D U-Net, gated stems, fibre branch, ibn_full, surface-anchor norm), but
16 slices (planes 5..20 of the 28-layer renders, surface at index 8 = Studio's window) and a native 96 px field; the two groups are drawn half and half.
   python3 -m utils.mae_pretrain_257 [--name mae_pherc0257_d16_4k] [--steps 4000] [--dry-run]
-> models/<name>.pth (train.py --init-weights compatible: utils.hercuenet_257 MAE257)"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from utils.hercuenet_257 import MAE192, PRIZE, tile_ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="mae_pherc0257_d16_4k")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--init", default=MAE192)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.chdir(REPO)
    tiles = tile_ids()
    groups = {"prize": [PRIZE], "tiles": tiles}
    command = [
        sys.executable, "-u", str(REPO / "old" / "mae_pretrain_nnunet.py"),
        "--name", args.name, "--init-weights", args.init,
        "--early-2d-unet", "--gated-stems", "--norm-mode", "ibn_full", "--fiber-coordinate-branch", "--data-norm-mode", "surface_anchor",
        "--ctx", "96", "--ds", "1", "--depth", "16", "--d-start", "5", "--d-end", "21",
        "--scroll-ids", str(PRIZE), *(str(t) for t in tiles), "--require-all-scrolls",
        "--physical-round-robin", "--physical-groups", json.dumps(groups),
        "--steps", str(args.steps), "--batch-size", str(args.batch_size), "--lr", "1e-4", "--seed", "257",
        "--log-dir", str(REPO / "runs_mae_257"), "--log-int", "50", "--save-int", "1000", "--no-figures",
    ]
    if args.dry_run:
        command.append("--dry-run")
    env = {**os.environ, "VESUVIUS_ZARR_PATH": str(REPO / "ves_zarrs2"), "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    subprocess.run(command, cwd=REPO, env=env, check=True)


if __name__ == "__main__":
    main()
