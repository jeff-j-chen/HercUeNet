"""The trainer's own end-of-run prize-sheet evaluation (the 2x2 `Evaluation/s<id>/Aggregated` figure with the soft red inklabel overlay, the Readability panels and the Line/* scalars),
rendered from a saved checkpoint in a lean process: same TensorboardVisualizer.add_evaluation_figures call, same tags, same epoch index as the in-trainer one, into the run's TensorBoard dir.
For runs whose in-trainer evaluation did not happen (the 50 GB container can OOM-kill a mix28 training at that point).
   python3 -m utils.eval_figure_257 hercuenet257_m_touch [--epoch 3]        (run folder name under models/runs)"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PRIZE = 20261203130000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--epoch", type=int, default=3)
    args = ap.parse_args()
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import torch
    from torch.utils.tensorboard import SummaryWriter

    from utils.config import Config, ScrollConfig, resolve_run_config
    from utils.model import create_model
    from utils.visualizer import TensorboardVisualizer

    checkpoint = REPO / "models" / "runs" / args.run / f"epoch_{args.epoch}.pth"
    run, _ = resolve_run_config(checkpoint)
    config = Config()
    for section in ("data", "model", "tra"):
        for name, value in run[section].items():
            if section == "data" and name == "scrolls":
                config.data.scrolls = [ScrollConfig(**item) for item in value]
            elif name != "probe_rois" and hasattr(getattr(config, section), name):
                setattr(getattr(config, section), name, value)
    config.model.compile_model = False
    config.tra.supcon = False
    config.tra.dann = False
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.data.zarr_path = str(REPO / "ves_zarrs2")
    config.data.vis_scroll_ids = [PRIZE]
    config.data.vis_preload_persistent = False
    config.data.line_metrics_tb = False  # utils.hercuenet_257_report writes the Line/* scalars from the full-sheet prediction (the single source of truth)
    config.data.ram_safe_vis = True
    model, _ = create_model(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state.get("state_dict", state))
    state = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in state.items() if not k.startswith(("supcon_head.", "domain_head."))}
    model.load_state_dict(state, strict=True)
    model.to(config.device).eval()

    log_dir = REPO / "runs" / args.run
    writer = SummaryWriter(str(log_dir))
    visualizer = TensorboardVisualizer(config, mode="train", scroll_id=PRIZE, shared_writer=writer, tag_prefix=f"s{PRIZE}/", load_test_frags=False)
    try:
        visualizer.load_visualization_volume()
        visualizer.add_evaluation_figures(args.epoch - 1, model)
    finally:
        visualizer.release_visualization_volume()
    writer.flush()
    writer.close()
    print(f"[eval-figure] {args.run}: epoch {args.epoch} -> {log_dir}", flush=True)


if __name__ == "__main__":
    main()
