"""HercUeNet as a PHerc0257 specialist: data registration, the run recipes ("arms") and the queue.

Corpus: the current prize sheet (alias 20261203130000 = prizesheet_12_3_flatboi) + the 19 hand-labelled hx6 tiles (utils/hx6_labels.py). No donor scrolls, no fragments.
  * train_masks/20261203130000.png: white = train, black = the left 25% of the sheet (validation); the tiles keep the train masks written by hx6_labels.py
  * dilated_inklabels/20261203130000.png: the ink strokes (255). The drawn text bands (grey 127 in the drawing dilated_inklabels/prizesheet_12_3.png, ink inside them
    255) are read through dilated_inklabels/20261203130000_bands.png by utils/line_grid.py (line_prior_source "explicit"); `python3 utils/prepare_prize_label.py`
    writes both files from the drawing.
Recipe = apply_mix6_run without the dual-scale head, the text-region gate, the asf cue and every donor: 3D nnU-Net with the early 2D U-Net, 192 px field, MAE start,
ring negatives + nnPU far background, 3 epochs; the input depth is --depth (16 = Studio's window, planes 5..20 of the 28-layer render, surface at index 8).

   python3 -m utils.hercuenet_257 setup                       prize alias, train mask (idempotent)
   python3 -m utils.hercuenet_257 setup_surface               detected-surface alias 20261203130001 (m_surf)
   python3 -m utils.hercuenet_257 train ARM [--smoke] [--dry-run]
   python3 -m utils.hercuenet_257 arms
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PRIZE = 20261203130000
PRIZE_RENDER = "prizesheet_12_3_flatboi"
SURF = 20261203130001    # the same render with the detected papyrus-air surface (utils/generate_surface_supervision.py) instead of the flat depth-13 one
HOLDOUT_LEFT = 0.25
MAE192 = "models/mae_nnunet_192_campaign34_early_gated_fiber_native96_surfacenorm_campaign40_2k.pth"
LINE_PRIOR_PX = 0.13     # ink share of a text line in pixels (13.2% measured on a fully drawn line)
LINE_PRIOR = 0.22        # the same line as a share of 16 px cells touching ink: the densest drawn windows have 10-20% ink pixels and 15-30% ink cells
EPOCHS = 3
DRAWS_PER_EPOCH = 40_000   # the 257-only arms (campaign 1)
MIX_DRAWS_PER_EPOCH = 70_000  # campaign 2: ~39% of them are 257 windows
PRIZE_WEIGHT, TILES_WEIGHT = 4, 3  # draw weights of the two 257 domains; every mix28 domain has 1 (0846A 2)


def tile_ids() -> list[int]:
    return [int(t["alias"]) for t in json.loads((REPO / "output" / "hx6_257_labelled" / "tiles.json").read_text())]


def setup() -> None:
    """flat alias of the prize sheet (zarr / mask link, surface, norm, anchors) and its train / validation mask."""
    import cv2
    import numpy as np

    sys.path.insert(0, str(REPO))
    import assemble_test_segments as assembler

    print(assembler.make_flat_alias(PRIZE_RENDER, str(PRIZE), str(REPO / "ves_zarrs2")), flush=True)
    mask = cv2.imread(str(REPO / "masks" / f"{PRIZE}.png"), cv2.IMREAD_GRAYSCALE)
    train = np.full(mask.shape, 255, np.uint8)
    train[:, :int(round(HOLDOUT_LEFT * mask.shape[1]))] = 0  # black = validation
    cv2.imwrite(str(REPO / "train_masks" / f"{PRIZE}.png"), train)
    bands = REPO / "dilated_inklabels" / f"{PRIZE}_bands.png"
    if not bands.is_file():
        raise FileNotFoundError(f"{bands}: run python3 utils/prepare_prize_label.py")


def setup_surface() -> None:
    """alias SURF = the prize sheet read along its detected surface (surface_labels/prizesheet_12_3_flatboi); labels, bands and the train mask are links to the flat alias."""
    import shutil

    import numpy as np

    sys.path.insert(0, str(REPO))
    import assemble_test_segments as assembler
    from utils.norm import compute_norm, ensure_surface_anchors, load_cached_norm

    detected = REPO / "surface_labels" / PRIZE_RENDER
    if not (detected / "depth.npy").is_file():
        raise FileNotFoundError(f"{detected}: python3 -m utils.generate_surface_supervision --scroll-id {PRIZE_RENDER} --z-start 4 --z-end 28")
    print(assembler.make_flat_alias(PRIZE_RENDER, str(SURF), str(REPO / "ves_zarrs2")), flush=True)
    target = REPO / "surface_labels" / str(SURF)
    for name in ("depth.npy", "confidence.npy"):
        shutil.copyfile(detected / name, target / name)
    (target / "metadata.json").write_text(json.dumps({"scroll_id": SURF, "detected_from": PRIZE_RENDER, "invalid_depth_value": 255}))
    link = REPO / "dilated_inklabels" / f"{SURF}_bands.png"
    if not link.exists():
        link.symlink_to(f"{PRIZE}_bands.png")
    for folder in ("dilated_inklabels", "train_masks"):
        path = REPO / folder / f"{SURF}.png"
        if not path.exists():
            path.symlink_to(f"{PRIZE}.png")
    for name in ("norm_cache.json", "surface_anchor_cache.json"):
        assembler._drop_json_key(str(REPO / "utils" / name), str(SURF))
    cache = str(REPO / "utils" / "norm_cache.json")
    if load_cached_norm(str(SURF), cache) is None:
        compute_norm(str(SURF), str(REPO / "ves_zarrs2"), cache_path=cache)
    ensure_surface_anchors([str(SURF)], str(REPO / "ves_zarrs2"))
    print("surface alias ready", flush=True)
    _ = np


# name -> (description, overrides); every arm starts from the same base recipe
ARMS = {
    "d8_base": "depth 8, no line prior (the old input depth, reference)",
    "d16_base": "depth 16, no line prior",
    "d16_lines": "depth 16 + explicit text bands: certain-negative gaps, line nnPU + label proportions (cell prior 0.22 = 13% of pixels)",
    "d16_lines_r34": "d16_lines + an ImageNet ResNet-34 encoder branch injected (zero-initialised) into the 2D U-Net",
    "d16_lines_mae257": "d16_lines started from the MAE continued on PHerc0257",
    "d16_lines_r34_mae257": "d16_lines_r34 started from the PHerc0257 MAE",
    "d16_lines_t8": "d16_lines with 8 px output cells (the default is 16 px)",
    # campaign 2: EVERY arm trains on mix28 + the 257 data (prize sheet weight 4, tiles weight 3, each mix28 domain 1, 0846A 2); base = m_base (8 px cells + explicit text bands)
    "m_base": "mix28 + 257, 8 px cells, explicit text bands (the campaign-2 reference)",
    "m_c4": "m_base with 4 px output cells (16x16 grid per 64 px centre: 4x the supervised cells)",
    "m_touch": "m_base with ring 0 / 0 / 4 and multitile_pos_only off: every cell of a window with ink is supervised",
    "m_gapneg": "m_base with the between-line gaps as 5x weighted hard negatives",
    "m_off_tiles": "m_base with the HerculeX tiles trained at window offset +2 (prize sheet stays -1)",
    "m_off_prize": "m_base with the prize sheet trained and read at window offset -3 (tiles stay -1)",
    "m_surf": "m_base with the prize sheet along its detected papyrus-air surface (alias 20261203130001, offset -3 = same mean window as flat)",
    "m_asf": "m_base with an ASF copy of each slice blended 50/50 into the input",
    # two heads: head 0 = the mix28 windows, head 1 = the 257 windows (prize + tiles); each window trains only its own head
    "m_dual_cos": "dual head, squared-cosine penalty between the heads' decoder / output weights",
    "m_dual_agree": "dual head, punish output differences on every window (the heads agree)",
    "m_dual_agree_cos": "dual head, weight cosine penalty + agreement on every window",
    "m_dual_donor_agree": "dual head, the 257 head is pulled to the (fixed) mix28 head on mix28 windows only: the specialist stays general where no 257 label speaks; free on 257 windows",
    "m_dual_agree_repel": "m_dual_donor_agree + cosine penalty + the heads are rewarded for DISAGREEING on 257 windows (the specialist must find what the general head misses)",
}
MAE257 = "models/mae_pherc0257_d16_4k.pth"


def apply_257_run(config, arm: str, depth: int | None = None) -> None:
    from utils.config import ScrollConfig

    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}: {sorted(ARMS)}")
    data, tra, dl, model = config.data, config.tra, config.dl, config.model
    depth = depth or (8 if arm.startswith("d8") else 16)
    tiles = tile_ids()
    everything = [PRIZE, *tiles]

    mix = arm.startswith("m_")
    if mix:
        _mix28_corpus(config)
    else:  # campaign 1: the 257 data alone, one prize-sheet domain and one tile domain, equally likely
        data.scrolls = []
        data.train_scroll_dict, data.train_scroll_weights = {}, []
        data.train_only_scroll_ids, data.extra_hard_negative_scroll_ids = [], []
        data.holdout_exclusion_dir = ""
        data.native_noise = ""
        data.epoch_draws = DRAWS_PER_EPOCH
    data.scrolls = [*data.scrolls, ScrollConfig(PRIZE, split_axis="x", train_split_frac=1 - HOLDOUT_LEFT),
                    *(ScrollConfig(t, split_axis="x", train_split_frac=1.0) for t in tiles)]
    data.train_scroll_dict = {**data.train_scroll_dict, "pherc0257_prize": [PRIZE], "pherc0257_tiles": tiles}
    data.train_scroll_weights = [*data.train_scroll_weights, *((PRIZE_WEIGHT, TILES_WEIGHT) if mix else (1, 1))]
    data.equalize_domain = ""
    data.simple_split = False
    data.validation_scroll_ids = [PRIZE]
    data.whole_patch_valid_scroll_ids = []
    data.label_free_vis_scroll_ids = []
    data.eval_heldout_tint = False
    # The in-trainer sheet evaluation OOM-killed three mix28 runs right after their last checkpoint (the 50 GB pod holds ~38 GB of staged training data + shared batches). So the trainer only
    # trains; the SAME figure (TensorboardVisualizer.add_evaluation_figures: the 2x2 with the soft red labels, rotated 180 deg, plus the Line/* scalars) is rendered from epoch_3.pth in its own
    # process straight after the run (python3 -m utils.eval_figure_257 <run>), into the run's TensorBoard dir. HERC_INTRAIN_EVAL=1 puts it back in the trainer.
    in_trainer = bool(os.environ.get("HERC_INTRAIN_EVAL"))
    data.vis_scroll_ids = [PRIZE] if in_trainer else []
    tra.eval_int_scrolls = 1 if in_trainer else 0
    # the sheet figure is built only when it is rendered and streams the volume from zarr: the default (a persistent preload of the sheet + its assets for the whole run) sits on top of the
    # staged training data and OOM-killed mix28 runs in the 50 GB container. The training data stays staged in RAM exactly as before.
    data.vis_preload_persistent = False
    data.ram_safe_vis = True
    # 6 dataloader workers instead of 8: the 50 GB pod (no swap possible) ran at ~100% and OOM-killed at the epoch-1 validation; HERC_WORKERS overrides
    dl.num_workers = int(os.environ.get("HERC_WORKERS", 6))
    for sid in everything:
        data.surface_window_offset_by_scroll[sid] = -1  # flat depth-13 renders: window start 13 - (depth - 1) // 2 - 1 (Studio's planes 5..20 at depth 16)

    # input depth and the 192 px field (apply_mix6_run), no dual scale, no text-region gate, no cue
    data.depth = depth
    data.context_size = 192
    dl.batch_size = 32
    tra.lr = 1e-4
    data.eval_infer_bs = 64
    data.eval_chunk_gb = 2.0
    data.ctx_jitter = 20
    dl.context_replace_margin = 14
    dl.context_replace_feather = 26
    model.dual_scale = False
    model.text_region_gate = False
    model.input_cue = ""
    config.init_weights = MAE192

    # strong nnPU on far background + ring negatives (apply_mix6_run)
    tra.pu_lambda = 3.0
    data.far_negative_share = 0.5
    data.far_negative_min_dist = 96
    data.ring_close_r, data.ring_gap_r, data.ring_shell_r = 2, 2, 4
    tra.dann_n_domains = len(data.train_scroll_dict)

    if "lines" in arm or mix:
        data.line_prior_scroll_ids = [PRIZE]
        data.line_prior_source = "explicit"
        data.line_gap_negative_scroll_ids = [PRIZE]
        data.line_gap_source = "explicit"
        data.explicit_negative_share = 0.35  # a third of the negative draws are windows of the between-line gaps
        tra.line_pu_lambda = 1.0
        tra.line_pu_prior = LINE_PRIOR
        tra.line_llp_lambda = 0.5
        tra.line_llp_prior = LINE_PRIOR
    if "r34" in arm:
        model.imagenet_encoder = "resnet34"
    if "mae257" in arm:
        config.init_weights = MAE257
    if arm.endswith("_t8") or mix:
        model.multitile_subtile = 8
        model.multitile_grid = 8
    if arm == "m_c4":
        model.multitile_subtile, model.multitile_grid = 4, 16
    if arm == "m_touch":
        data.ring_close_r, data.ring_gap_r, data.ring_shell_r = 0, 0, 4
        model.multitile_pos_only = False
    if arm == "m_gapneg":
        tra.explicit_negative_weight = 5.0
    if arm == "m_off_prize":
        data.surface_window_offset_by_scroll[PRIZE] = -3
    if arm == "m_off_tiles":
        for sid in tiles:
            data.surface_window_offset_by_scroll[sid] = 2
    if arm == "m_asf":
        model.input_prefilter, model.input_prefilter_mix = "asf", 0.5
    if arm == "m_surf":
        _use_alias(config, SURF)
        data.surface_window_offset_by_scroll[SURF] = -3
    if arm.startswith("m_dual"):
        _dual_head(config, arm)

    data.ring_pu_scroll_ids = []
    tra.seed = 17
    data.coordinate_hash_seed = 17
    tra.n_epochs = tra.eval_int = tra.save_int = EPOCHS
    tra.save_epochs = tuple(range(1, EPOCHS + 1))
    tra.warmup_epochs = 1
    run = f"hercuenet257_{arm}"
    config.run_name = config.exp_name = run
    config.model_dir = f"models/runs/{run}"
    config.save_final = f"{config.model_dir}/final.pth"
    tra.log_dir = "./runs"


def _use_alias(config, alias: int) -> None:
    """the prize-sheet domain runs on `alias` (same pixels, other surface)."""
    data = config.data
    swap = lambda ids: [alias if int(i) == PRIZE else i for i in ids]
    data.scrolls = [type(s)(alias, split_axis=s.split_axis, train_split_frac=s.train_split_frac) if int(s.scroll_id) == PRIZE else s for s in data.scrolls]
    data.train_scroll_dict = {k: swap(v) for k, v in data.train_scroll_dict.items()}
    for name in ("validation_scroll_ids", "line_prior_scroll_ids", "line_gap_negative_scroll_ids", "vis_scroll_ids"):
        setattr(data, name, swap(getattr(data, name)))


def _mix28_corpus(config) -> None:
    """the mix28 training corpus (14 0846A hand sheets as one domain + 9 donor-scroll domains, the prize-sheet exclusion masks, native noise for the fine scans), WITHOUT the
    mix6 recipe pieces HercUeNet 257 does not use (asf cue, dual scale, text gate). Needs VESUVIUS_CORPUS=mix28 in the environment before utils.config is imported."""
    from utils.config import apply_mix6_run
    from utils import mix6

    if mix6.CORPUS != "mix28":
        raise SystemExit(f"VESUVIUS_CORPUS must be mix28 (is {mix6.CORPUS!r}): utils.hercuenet_257 train sets it")
    apply_mix6_run(config)
    data, tra, model = config.data, config.tra, config.model
    model.input_cue = ""
    data.cue_dropout_prob, data.cue_dropout_prob_by_scroll, data.depth_cue_dirs = 0.0, {}, {}
    tra.cue_head_prefixes, tra.cue_head_lr_scale = (), 1.0
    data.epoch_draws = MIX_DRAWS_PER_EPOCH
    data.train_scroll_weights = list(data.train_scroll_weights)


def _dual_head(config, arm: str) -> None:
    """head 0 answers the mix28 windows, head 1 the 257 windows (the last two domains); the arms differ in how the heads are tied together."""
    data, tra, model = config.data, config.tra, config.model
    names = list(data.train_scroll_dict)
    model.dual_head = True
    model.dual_eval_head = 1
    tra.dual_head_domains = tuple(i for i, name in enumerate(names) if name.startswith("pherc0257"))
    tra.dual_cos_lambda = tra.dual_diff_lambda = tra.dual_repel_lambda = 0.0
    if arm == "m_dual_cos":
        tra.dual_cos_lambda = 0.5
    elif arm == "m_dual_agree":
        tra.dual_diff_lambda, tra.dual_diff_scope = 1.0, "all"
    elif arm == "m_dual_agree_cos":
        tra.dual_cos_lambda, tra.dual_diff_lambda, tra.dual_diff_scope = 0.5, 1.0, "all"
    elif arm == "m_dual_donor_agree":
        tra.dual_diff_lambda, tra.dual_diff_scope, tra.dual_agree_stopgrad = 1.0, "head0", "head0"
    elif arm == "m_dual_agree_repel":
        tra.dual_cos_lambda = 0.5
        tra.dual_diff_lambda, tra.dual_diff_scope, tra.dual_agree_stopgrad = 1.0, "head0", "head0"
        tra.dual_repel_lambda, tra.dual_repel_scope = 0.5, "head1"


def apply_smoke(config) -> None:
    """a few hundred draws, one epoch, small batch, into models/runs_smoke (the stock --smoke reads 0846A figures)."""
    config.model_dir = f"models/runs_smoke/{config.run_name}"
    config.save_final = f"{config.model_dir}/final.pth"
    config.tra.log_dir = "./runs_smoke"
    config.tra.n_epochs = config.tra.eval_int = config.tra.save_int = 1
    config.tra.save_epochs = (1,)
    config.tra.warmup_epochs = 0
    config.data.epoch_draws = int(os.environ.get("SMOKE_DRAWS", 384))
    config.dl.batch_size = int(os.environ.get("SMOKE_BATCH", 8))
    config.dl.num_workers = 4
    if not os.environ.get("SMOKE_EVAL"):  # the in-trainer sheet evaluation takes ~5 min; SMOKE_EVAL=1 keeps it
        config.data.vis_scroll_ids = []
        config.tra.eval_int_scrolls = 0


def archive_unfinished(run: str) -> None:
    """a killed run leaves models/runs/<run> and runs/<run> behind, and train.py then trains into <run>_2 / _3 (so the queue never finds the checkpoints and TensorBoard splits the run).
    Move any such unfinished leftovers (no final epoch checkpoint) out of the way, into models/runs_killed and runs_killed (not under TensorBoard's ./runs), so a retry keeps the plain name."""
    import shutil
    import time

    models, logs = REPO / "models" / "runs" / run, REPO / "runs" / run
    if (models / f"epoch_{EPOCHS}.pth").is_file():
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for source, root in ((models, "models/runs_killed"), (logs, "runs_killed")):
        if source.is_dir():
            target = REPO / root / f"{run}_{stamp}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            print(f"[archive] unfinished {source} -> {target}", flush=True)


def train(arm: str, smoke: bool = False, dry_run: bool = False, depth: int | None = None, run_name: str = "") -> None:
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}: {sorted(ARMS)}")
    if not arm.startswith("m_"):  # standing rule: every training run uses mix28 + 257; the d* arms (257 only) are finished campaign-1 references
        raise SystemExit(f"refusing to train {arm!r}: it does not include the mix28 corpus. Every run must be an m_* arm (mix28 + 257).")
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    if arm.startswith("m_"):
        os.environ["VESUVIUS_CORPUS"] = "mix28"  # read by utils.mix6 at import
    import shutil

    import train as trainer_module

    def configure(config) -> None:
        apply_257_run(config, arm, depth)
        if smoke:
            config.run_name = config.exp_name = f"smoke_{arm}"
            apply_smoke(config)
            for stale in (config.model_dir, os.path.join(config.tra.log_dir, config.run_name)):
                shutil.rmtree(REPO / stale, ignore_errors=True)

    finished = REPO / "models" / "runs" / f"hercuenet257_{arm}" / f"epoch_{EPOCHS}.pth"
    if finished.is_file() and not (smoke or dry_run or run_name):
        print(f"[skip] {finished} exists: not retraining (delete it to retrain)", flush=True)
        return
    if not (smoke or dry_run or run_name):
        archive_unfinished(f"hercuenet257_{arm}")
    sys.argv = ["train.py", *(["--dry-run"] if dry_run else []), *(["-n", run_name] if run_name else [])]
    trainer_module.main(configure=configure)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("setup", "setup_surface", "train", "arms"))
    ap.add_argument("arm", nargs="?")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--run-name", default="")
    args = ap.parse_args()
    if args.command == "arms":
        for name, text in ARMS.items():
            print(f"{name:24s} {text}")
    elif args.command == "setup":
        setup()
    elif args.command == "setup_surface":
        setup_surface()
    else:
        if not args.arm:
            ap.error("train needs an arm")
        train(args.arm, args.smoke, args.dry_run, args.depth, args.run_name)


if __name__ == "__main__":
    main()
