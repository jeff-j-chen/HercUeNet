"""Render the current PHerc0257 prize sheet (tifxyz/prizesheet_12_3_flatboi) over its full mesh grid as a 28-layer 9.362 um uint8 zarr, exactly like the earlier
prize sheet (assemble_training_segments._assemble_0257): ves_zarrs2/prizesheet_12_3_flatboi.zarr + masks/extras/prizesheet_12_3_flatboi.png (linked into masks/).
Re-run with --force after the mesh is edited.
   python3 utils/render_prize_257_final.py [--force] [--workers 32]"""
import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import assemble_test_segments as assembler
from assemble_training_segments import VOL_0257, ZARR_DIR
from utils.final_prize_257 import FINAL_MESH


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(assembler.EXTRAS_MASK_DIR, exist_ok=True)
    _, status = assembler.render_fragment(
        FINAL_MESH, FINAL_MESH, *VOL_0257, args.workers, ZARR_DIR, assembler.SCRIPT_DIR, assembler.DEFAULT_CHUNK_DEPTH, assembler.DEFAULT_CHUNK_Y,
        assembler.DEFAULT_CHUNK_X,
        force=args.force, mask_dir=assembler.EXTRAS_MASK_DIR, output_dtype=assembler.EXTRAS_DTYPE, drop_cache=True, crop_valid=False)
    if not status.startswith("OK"):
        raise SystemExit(f"render {FINAL_MESH}: {status}")
    link = os.path.join(assembler.MASK_DIR, f"{FINAL_MESH}.png")
    if not os.path.lexists(link):
        os.symlink(os.path.join(assembler.EXTRAS_SUBDIR, f"{FINAL_MESH}.png"), link)
    print(f"[render] {FINAL_MESH}: {status}")


if __name__ == "__main__":
    main()
