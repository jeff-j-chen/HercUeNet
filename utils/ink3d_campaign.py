"""Segmentation-Free 3D Ink Detection Campaign Runner (`v3d_01..v3d_04`).

Trains single-model, crop-self-contained 3D ink detectors directly on raw 3D CT crops (<= 2.5 mm per side)
across 5 physical scrolls (7 labeled sheets, including 3 stacked layers of PHerc0500P2 simultaneously) and
evaluates blind 3D Hann-blended volume inference on held-out splits (`343_letters`, `500P2_m1`, `0343P`)
and strictly unseen holdout scroll `PHerc0009B` (`0009B_487`).

Usage:
  python3 -m utils.ink3d_campaign --list
  python3 -m utils.ink3d_campaign --smoke
  python3 -m utils.ink3d_campaign --run-one <name>
  python3 -m utils.ink3d_campaign --queue
  python3 -m utils.ink3d_campaign --report
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parent.parent
_utils_dir = str(REPO / "utils")
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _utils_dir]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils.ink3d_data import (
    DUAL_ALL_TRAIN_3D_GROUPS,
    HOLDOUT_SCROLL_GROUPS,
    RAW3D_CACHE_ROOT,
    TRAIN_SCROLL_GROUPS,
    Ink3DVolumeDataset,
)
from utils.ink3d_eval import (
    evaluate_sheet_from_blind_3d_tiling,
    verify_competition_compliance,
)
from utils.ink3d_model import Ink3DModelConfig, SegmentationFreeInk3DNet

LOG_ROOT = REPO / "runs_ink3d"
MODEL_ROOT = REPO / "models" / "runs_ink3d"
CONSOLE_LOGS = REPO / "logs_ink3d"
OUT_ROOT = REPO / "output" / "ink3d_study"

EVAL_SHEETS = ("paris2_fr143", "343_letters", "500P2_m1", "0343P", "0009B_487")


@dataclass
class Ink3DRunSpec:
    name: str
    desc: str
    model_cfg: Ink3DModelConfig
    epochs: int = 8
    batch_size: int = 4
    samples_per_epoch: int = 2880
    val_samples: int = 480
    lr: float = 3e-4
    pos_weight: float = 1.5
    dice_weight: float = 0.30
    aux_surf_lambda: float = 0.35
    aux_norm_lambda: float = 0.20
    dual_cross_neg_lambda: float = 0.25
    dual_agree_pos_lambda: float = 0.20
    dual_learned_agree_lambda: float = 0.25
    ema_decay: float = 0.992
    eval_batch_size: int = 6
    verso_negatives: bool = False


RUNS_3D: Dict[str, Ink3DRunSpec] = OrderedDict([
    (
        "v3d_05_foveated_2vx_recto_verso",
        Ink3DRunSpec(
            name="v3d_05_foveated_2vx_recto_verso",
            desc="Crown 3D: Dual-Head Domain-Routed (6 Exposed + 5 Inner) + Foveated 256^3+96^3 at Fine 2x2x2 (18.7um) + Recto-Pos / Verso-Backside Negs + Co-Distill",
            model_cfg=Ink3DModelConfig(
                arch="foveated_256_96", crop_size=256, core_size=64, subcube=2, fovea_size=96,
                channels=(32, 64, 128, 256), use_aux_surface=True, dual_regime_heads=True, use_mednext=True, drop=0.05,
            ),
            epochs=8, batch_size=4, samples_per_epoch=2880, lr=3e-4, pos_weight=2.0, eval_batch_size=8, verso_negatives=True,
        ),
    ),
    (
        "v3d_04_foveated_256_96_dual",
        Ink3DRunSpec(
            name="v3d_04_foveated_256_96_dual",
            desc="Dual-Head Domain-Routed Foveated 256^3 + 96^3 (Head0=6 Exposed Frags, Head1=5 Inner, 4vx=37um) + Co-Distill + Aux Surf/Normal",
            model_cfg=Ink3DModelConfig(
                arch="foveated_256_96", crop_size=256, core_size=64, subcube=4, fovea_size=96,
                channels=(32, 64, 128, 256), use_aux_surface=True, dual_regime_heads=True, use_mednext=True, drop=0.05,
            ),
            epochs=8, batch_size=4, samples_per_epoch=2880, lr=3e-4, pos_weight=1.5, eval_batch_size=12,
        ),
    ),
    (
        "v3d_02_strided256_wide128_dual",
        Ink3DRunSpec(
            name="v3d_02_strided256_wide128_dual",
            desc="Dual-Head Domain-Routed (Head0=6 Exposed Frags, Head1=5 Inner) + Strided-2 256^3 -> Wide 128^3 Core (8vx=75um) + Co-Distill + Aux Surf/Normal",
            model_cfg=Ink3DModelConfig(
                arch="strided_256_128", crop_size=256, core_size=128, subcube=8, fovea_size=128,
                channels=(32, 64, 128, 256), use_aux_surface=True, dual_regime_heads=True, use_mednext=True, drop=0.05,
            ),
            epochs=8, batch_size=4, samples_per_epoch=2880, lr=3e-4, pos_weight=1.5, eval_batch_size=12,
        ),
    ),
    (
        "v3d_03_native160_pure3d_dual",
        Ink3DRunSpec(
            name="v3d_03_native160_pure3d_dual",
            desc="Dual-Head Domain-Routed (Head0=6 Exposed Frags, Head1=5 Inner) + Native 1x 160^3 Pure 3D U-Net (4vx=37um) + Co-Distill + Aux Surf/Normal",
            model_cfg=Ink3DModelConfig(
                arch="native_160_64", crop_size=160, core_size=64, subcube=4, fovea_size=64,
                channels=(24, 48, 96, 192), use_aux_surface=True, dual_regime_heads=True, use_mednext=True, drop=0.05,
            ),
            epochs=8, batch_size=2, samples_per_epoch=2560, lr=2.5e-4, pos_weight=1.5, eval_batch_size=8,
        ),
    ),
    (
        "v3d_01_foveated_256_96_single_ctrl",
        Ink3DRunSpec(
            name="v3d_01_foveated_256_96_single_ctrl",
            desc="Single-Head Control: Foveated 3D (256^3 + 96^3 -> 64^3 core, 4vx=37um) + Balanced On-Sheet Negs + Aux Surf/Normal (no domain routing)",
            model_cfg=Ink3DModelConfig(
                arch="foveated_256_96", crop_size=256, core_size=64, subcube=4, fovea_size=96,
                channels=(32, 64, 128, 256), use_aux_surface=True, dual_regime_heads=False, use_mednext=True, drop=0.05,
            ),
            epochs=8, batch_size=4, samples_per_epoch=2880, lr=3e-4, pos_weight=1.5, eval_batch_size=12,
        ),
    ),
])


def _masked_bce_dice_3d(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float = 4.0,
    dice_weight: float = 0.30,
) -> torch.Tensor:
    logits_f = logits.float().squeeze(1)
    targets_f = targets.float()
    mask_f = mask.float()
    denom = mask_f.sum().clamp(min=1.0)
    pw = logits_f.new_tensor(float(pos_weight))
    bce = (F.binary_cross_entropy_with_logits(logits_f, targets_f, pos_weight=pw, reduction="none") * mask_f).sum() / denom
    if dice_weight <= 0:
        return bce
    probs = torch.sigmoid(logits_f) * mask_f
    tgt_m = targets_f * mask_f
    inter = (probs * tgt_m).sum(dim=(1, 2, 3))
    card = probs.sum(dim=(1, 2, 3)) + tgt_m.sum(dim=(1, 2, 3))
    has_sup = (mask_f.sum(dim=(1, 2, 3)) > 0).float()
    dice_loss = ((1.0 - (2.0 * inter + 1.0) / (card + 1.0)) * has_sup).sum() / has_sup.sum().clamp(min=1.0)
    return bce + float(dice_weight) * dice_loss


@torch.no_grad()
def _eval_3d_loader(model: SegmentationFreeInk3DNet, loader: DataLoader, spec: Ink3DRunSpec, device: str) -> dict:
    model.eval()
    all_y, all_p, all_sy, all_sp = [], [], [], []
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        ink_y = batch["ink_label"].to(device, non_blocking=True)
        ink_m = batch["ink_mask"].to(device, non_blocking=True)
        surf_y = batch["surf_label"].to(device, non_blocking=True)
        surf_m = batch["surf_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            out = model.forward_with_aux(x)
            loss = _masked_bce_dice_3d(out["ink_logit"], ink_y, ink_m, spec.pos_weight, spec.dice_weight)
        total_loss += float(loss.item())
        n_batches += 1

        p_ink = torch.sigmoid(out["ink_logit"].float().squeeze(1)).cpu().numpy()
        y_np = ink_y.cpu().numpy()
        m_np = ink_m.cpu().numpy() > 0.5
        if m_np.any():
            all_y.append(y_np[m_np].astype(np.uint8))
            all_p.append(p_ink[m_np].astype(np.float32))

        p_surf = torch.sigmoid(out["surf_logit"].float().squeeze(1)).cpu().numpy()
        sy_np = surf_y.cpu().numpy()
        sm_np = surf_m.cpu().numpy() > 0.5
        if sm_np.any():
            all_sy.append(sy_np[sm_np].astype(np.uint8))
            all_sp.append(p_surf[sm_np].astype(np.float32))

    yv = np.concatenate(all_y) if all_y else np.array([0, 1], dtype=np.uint8)
    pv = np.concatenate(all_p) if all_p else np.array([0.5, 0.5], dtype=np.float32)
    pos, neg = int((yv == 1).sum()), int((yv == 0).sum())
    wb = np.where(yv == 1, 1.0, float(pos) / max(float(neg), 1.0))
    pr_raw = float(average_precision_score(yv, pv)) if len(np.unique(yv)) > 1 else 0.0
    pr_bal = float(average_precision_score(yv, pv, sample_weight=wb)) if len(np.unique(yv)) > 1 else 0.0
    roc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) > 1 else 0.5

    syv = np.concatenate(all_sy) if all_sy else np.array([0, 1], dtype=np.uint8)
    spv = np.concatenate(all_sp) if all_sp else np.array([0.0, 1.0], dtype=np.float32)
    surf_f1 = float(f1_score(syv, (spv > 0.5).astype(np.uint8), zero_division=0))
    return {
        "loss": round(total_loss / max(1, n_batches), 4),
        "pr_raw": round(pr_raw, 4),
        "pr_bal50": round(pr_bal, 4),
        "roc": round(roc, 4),
        "surf_f1": round(surf_f1, 4),
        "pos_rate": round(float(yv.mean()), 4),
    }


def done_marker(name: str) -> Path:
    return CONSOLE_LOGS / f"{name}.done.json"


def is_done(name: str) -> bool:
    return done_marker(name).is_file() and (MODEL_ROOT / name / "final.pth").is_file()


def train_and_evaluate_one(name: str, smoke: bool = False) -> dict:
    spec = RUNS_3D[name]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(17)
    np.random.seed(17)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"\n{'=' * 92}\n[ink3d] {name} — {spec.desc}\n{'=' * 92}", flush=True)
    model = SegmentationFreeInk3DNet(spec.model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[ink3d] Parameters: {n_params:,d} ({n_params / 1e6:.2f}M) | crop={spec.model_cfg.crop_size}^3 ({spec.model_cfg.crop_size * 0.009362:.2f} mm)", flush=True)

    # Mandatory pre-flight competition-rule compliance check
    verify_competition_compliance(model, device=device)
    print("[ink3d] Competition-rule compliance PASSED (<=2.5mm crop, single-crop self-contained, zero batch leakage).", flush=True)

    # If Dual-Head run starts while tmux `dl` is finishing exposed-fragment zstd decoding, wait cleanly for DONE
    if spec.model_cfg.dual_regime_heads and not smoke:
        dl_st_p = REPO / "_ves_tmp" / "logs_3d" / "dl_frags_status.txt"
        while dl_st_p.exists() and dl_st_p.read_text().strip() == "RUNNING":
            print("[ink3d] Waiting for tmux 'dl' exposed-fragment 3D chunk assembly to finish...", flush=True)
            time.sleep(15)
        if dl_st_p.exists() and dl_st_p.read_text().strip() == "FAILED":
            raise RuntimeError("Exposed-fragment 3D chunk assembly in tmux 'dl' reported FAILED")

    n_tr = 32 if smoke else spec.samples_per_epoch
    n_va = 16 if smoke else spec.val_samples
    n_ep = 1 if smoke else spec.epochs
    active_groups = DUAL_ALL_TRAIN_3D_GROUPS if spec.model_cfg.dual_regime_heads else TRAIN_SCROLL_GROUPS

    train_ds = Ink3DVolumeDataset(
        active_groups,
        crop_size=spec.model_cfg.crop_size,
        core_size=spec.model_cfg.core_size,
        subcube=spec.model_cfg.subcube,
        samples_per_epoch=n_tr,
        is_train=True,
        augment_oh=True,
        verso_negatives=spec.verso_negatives,
        balance_regimes=spec.model_cfg.dual_regime_heads,
    )
    val_ds = Ink3DVolumeDataset(
        active_groups,
        crop_size=spec.model_cfg.crop_size,
        core_size=spec.model_cfg.core_size,
        subcube=spec.model_cfg.subcube,
        samples_per_epoch=n_va,
        is_train=False,
        augment_oh=False,
        verso_negatives=spec.verso_negatives,
        seed=101,
    )
    holdout_ds = Ink3DVolumeDataset(
        HOLDOUT_SCROLL_GROUPS,
        crop_size=spec.model_cfg.crop_size,
        core_size=spec.model_cfg.core_size,
        subcube=spec.model_cfg.subcube,
        samples_per_epoch=max(16, n_va // 2),
        is_train=False,
        augment_oh=False,
        verso_negatives=spec.verso_negatives,
        seed=202,
    )

    nw = 0 if smoke else 4
    train_loader = DataLoader(train_ds, batch_size=spec.batch_size, shuffle=False, num_workers=nw, pin_memory=(device == "cuda"), persistent_workers=(nw > 0))
    val_loader = DataLoader(val_ds, batch_size=spec.batch_size, shuffle=False, num_workers=min(2, nw), pin_memory=(device == "cuda"))
    holdout_loader = DataLoader(holdout_ds, batch_size=spec.batch_size, shuffle=False, num_workers=min(2, nw), pin_memory=(device == "cuda"))

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=0.0)
    total_steps = max(1, n_ep * len(train_loader))
    warmup_steps = max(1, len(train_loader))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    writer = None if smoke else SummaryWriter(log_dir=str(LOG_ROOT / name))

    t_start = time.time()
    global_step = 0
    last_val = {}
    last_hold = {}

    for ep in range(1, n_ep + 1):
        model.train()
        ep_loss = 0.0
        tr_y, tr_p = [], []
        t_ep = time.time()

        for step_i, batch in enumerate(train_loader, 1):
            x = batch["x"].to(device, non_blocking=True)
            ink_y = batch["ink_label"].to(device, non_blocking=True)
            ink_m = batch["ink_mask"].to(device, non_blocking=True)
            surf_y = batch["surf_label"].to(device, non_blocking=True)
            surf_m = batch["surf_mask"].to(device, non_blocking=True)
            norm6_y = batch["normal_outer6"].to(device, non_blocking=True)
            is_inner = batch["is_inner"].to(device, non_blocking=True).bool()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                out = model.forward_with_aux(x)
                if spec.model_cfg.dual_regime_heads:
                    frag_l = out["frag_logit"]
                    inner_l = out["inner_logit"]
                    agree_l = out["ink_logit"]
                    routed_l = torch.where(is_inner.view(-1, 1, 1, 1, 1), inner_l, frag_l)
                    other_l = torch.where(is_inner.view(-1, 1, 1, 1, 1), frag_l, inner_l)

                    # 1. Domain-routed primary BCE+Dice (Head 0 = 6 exposed frags, Head 1 = 5 inner sheets)
                    loss = _masked_bce_dice_3d(routed_l, ink_y, ink_m, spec.pos_weight, spec.dice_weight)

                    # 2. Universal Cross-Head Negative Suppression across ALL 11 sheets + verso backsides + air
                    if spec.dual_cross_neg_lambda > 0:
                        neg_m = ((ink_y < 0.5) & (ink_m > 0.5)).float()
                        if neg_m.sum() > 0:
                            oth_f = other_l.float().squeeze(1)
                            c_neg = (F.binary_cross_entropy_with_logits(oth_f, torch.zeros_like(oth_f), reduction="none") * neg_m).sum() / neg_m.sum().clamp(min=1.0)
                            loss = loss + spec.dual_cross_neg_lambda * c_neg

                    # 3. Cross-Head Positive Co-Distillation (exposed <-> inner sub-surface ink agreement)
                    if spec.dual_agree_pos_lambda > 0:
                        p_act = torch.sigmoid(routed_l.detach().float().squeeze(1))
                        pos_conf = ((ink_y > 0.5) & (ink_m > 0.5) & (p_act > 0.5)).float()
                        if pos_conf.sum() > 0:
                            p_oth = torch.sigmoid(other_l.float().squeeze(1))
                            c_pos = (((p_oth - p_act) ** 2) * pos_conf).sum() / pos_conf.sum().clamp(min=1.0)
                            loss = loss + spec.dual_agree_pos_lambda * c_pos

                    # 4. Supervise unified single-model learned noisy-AND output on inner scrolls + universal negatives
                    if spec.dual_learned_agree_lambda > 0:
                        la_m = ((is_inner.view(-1, 1, 1, 1) | (ink_y < 0.5)).float()) * ink_m.float()
                        if la_m.sum() > 0:
                            loss = loss + spec.dual_learned_agree_lambda * _masked_bce_dice_3d(agree_l, ink_y, la_m, spec.pos_weight, spec.dice_weight)
                else:
                    loss = _masked_bce_dice_3d(out["ink_logit"], ink_y, ink_m, spec.pos_weight, spec.dice_weight)

                if spec.aux_surf_lambda > 0:
                    loss_surf = _masked_bce_dice_3d(out["surf_logit"], surf_y, surf_m, pos_weight=2.0, dice_weight=0.25)
                    loss = loss + spec.aux_surf_lambda * loss_surf
                if spec.aux_norm_lambda > 0:
                    on_s = ((surf_y > 0.5) & (surf_m > 0.5)).float().unsqueeze(1)
                    s_cnt = (on_s.sum() * 6.0).clamp(min=1.0)
                    loss_n6 = (F.smooth_l1_loss(out["normal_outer6"].float(), norm6_y.float(), reduction="none") * on_s).sum() / s_cnt
                    loss = loss + spec.aux_norm_lambda * loss_n6

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            with torch.no_grad():
                d = spec.ema_decay
                for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(d).add_(p_src.data, alpha=1.0 - d)

            ep_loss += float(loss.item())
            with torch.no_grad():
                m_np = ink_m.cpu().numpy() > 0.5
                if m_np.any() and len(tr_y) < 120:
                    tr_y.append(ink_y.cpu().numpy()[m_np].astype(np.uint8))
                    tr_p.append(torch.sigmoid(out["ink_logit"].detach().float().squeeze(1)).cpu().numpy()[m_np].astype(np.float32))

            if step_i % 100 == 0 or step_i == len(train_loader):
                print(
                    f"  [ep {ep}/{n_ep} step {step_i:4d}/{len(train_loader)}] "
                    f"loss={ep_loss / step_i:.4f} lr={opt.param_groups[0]['lr']:.2e} ({time.time() - t_ep:.1f}s)",
                    flush=True,
                )

        yv = np.concatenate(tr_y) if tr_y else np.array([0, 1], dtype=np.uint8)
        pv = np.concatenate(tr_p) if tr_p else np.array([0.5, 0.5], dtype=np.float32)
        pos, neg = int((yv == 1).sum()), int((yv == 0).sum())
        wb = np.where(yv == 1, 1.0, float(pos) / max(float(neg), 1.0))
        tr_pr_bal = float(average_precision_score(yv, pv, sample_weight=wb)) if len(np.unique(yv)) > 1 else 0.0
        tr_roc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) > 1 else 0.5

        eval_net = ema_model if ep >= 2 else model
        last_val = _eval_3d_loader(eval_net, val_loader, spec, device)
        last_hold = _eval_3d_loader(eval_net, holdout_loader, spec, device)
        print(
            f"[EPOCH {ep}/{n_ep}] Train BalPR={tr_pr_bal:.4f} (ROC={tr_roc:.4f}) | "
            f"3D-Val BalPR={last_val['pr_bal50']:.4f} (ROC={last_val['roc']:.4f}, SurfF1={last_val['surf_f1']:.3f}) | "
            f"Unseen 0009B 3D BalPR={last_hold['pr_bal50']:.4f} (ROC={last_hold['roc']:.4f}, SurfF1={last_hold['surf_f1']:.3f})",
            flush=True,
        )
        if writer is not None:
            writer.add_scalar("Loss/Train", ep_loss / max(1, len(train_loader)), ep)
            writer.add_scalar("Loss/Valid_3D", last_val["loss"], ep)
            writer.add_scalar("AUC/Bal50_PR_3D/Train", tr_pr_bal, ep)
            writer.add_scalar("AUC/ROC_3D/Train", tr_roc, ep)
            writer.add_scalar("AUC/Bal50_PR_3D/Valid", last_val["pr_bal50"], ep)
            writer.add_scalar("AUC/ROC_3D/Valid", last_val["roc"], ep)
            writer.add_scalar("AUC/Bal50_PR_3D/Holdout_0009B", last_hold["pr_bal50"], ep)
            writer.add_scalar("AUC/ROC_3D/Holdout_0009B", last_hold["roc"], ep)
            writer.add_scalar("Surface3D/F1/Valid", last_val["surf_f1"], ep)
            writer.add_scalar("Surface3D/F1/Holdout_0009B", last_hold["surf_f1"], ep)
            writer.flush()

    if writer is not None:
        writer.close()

    if smoke:
        print(f"[smoke] {name} passed forward+backward+eval cleanly!", flush=True)
        return {"smoke": True, "val": last_val, "holdout": last_hold}

    ckpt_dir = MODEL_ROOT / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "final.pth"
    torch.save(
        {
            "run_name": name,
            "model_cfg": asdict(spec.model_cfg),
            "model_state_dict": ema_model.state_dict(),
        },
        ckpt_path,
    )
    print(f"[ink3d] Saved single-model submission checkpoint -> {ckpt_path}", flush=True)

    # Full blind global-lattice 3D Hann tiling + segmentation-free 3D MIPs + unrolled 2x2 oracle sheet evaluation!
    run_out = OUT_ROOT / name
    sheet_metrics = {}
    for sname in EVAL_SHEETS:
        if sname == "paris2_fr143" and not (RAW3D_CACHE_ROOT / "paris2_fr143").is_dir():
            continue
        t_ev = time.time()
        st = evaluate_sheet_from_blind_3d_tiling(
            name, ema_model, sname, run_out, device=device,
            batch_size=spec.eval_batch_size, tta_flips=False, verso_negatives=spec.verso_negatives,
        )
        sheet_metrics[sname] = st
        va = st["valid"]
        print(
            f"[eval-3d:{sname}] ({st['n_3d_windows']} blind 3D cubes in {time.time() - t_ev:.1f}s) "
            f"Held-Out Sheet Bal50_PR={va.get('bal50_pr_auc', 0.0):.4f} "
            f"(Raw_PR={va.get('raw_pr_auc', 0.0):.4f}, ROC={va.get('roc_auc', 0.0):.4f})",
            flush=True,
        )

    payload = {
        "name": name,
        "desc": spec.desc,
        "arch": spec.model_cfg.arch,
        "crop_size": spec.model_cfg.crop_size,
        "core_size": spec.model_cfg.core_size,
        "subcube": spec.model_cfg.subcube,
        "elapsed_sec": round(time.time() - t_start, 1),
        "val_3d": last_val,
        "holdout_0009b_3d": last_hold,
        "sheet_metrics": sheet_metrics,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    CONSOLE_LOGS.mkdir(parents=True, exist_ok=True)
    done_marker(name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del model, ema_model
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return payload


def generate_report() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, spec in RUNS_3D.items():
        if not is_done(name):
            continue
        d = json.loads(done_marker(name).read_text(encoding="utf-8"))
        sm = d.get("sheet_metrics", {})
        rows.append({
            "name": name,
            "arch": d["arch"],
            "crop_vx": d["crop_size"],
            "subcube_vx": d["subcube"],
            "val3d_balpr": d["val_3d"]["pr_bal50"],
            "val3d_surff1": d["val_3d"]["surf_f1"],
            "hold0009b_3d_balpr": d["holdout_0009b_3d"]["pr_bal50"],
            "sheet_fr143_val_balpr": sm.get("paris2_fr143", {}).get("valid", {}).get("bal50_pr_auc", 0.0),
            "sheet_343_val_balpr": sm.get("343_letters", {}).get("valid", {}).get("bal50_pr_auc", 0.0),
            "sheet_343_val_roc": sm.get("343_letters", {}).get("valid", {}).get("roc_auc", 0.0),
            "sheet_500p2_val_balpr": sm.get("500P2_m1", {}).get("valid", {}).get("bal50_pr_auc", 0.0),
            "sheet_0343p_val_balpr": sm.get("0343P", {}).get("valid", {}).get("bal50_pr_auc", 0.0),
            "unseen_0009b_balpr": sm.get("0009B_487", {}).get("valid", {}).get("bal50_pr_auc", 0.0),
            "unseen_0009b_roc": sm.get("0009B_487", {}).get("valid", {}).get("roc_auc", 0.0),
        })
    if not rows:
        return
    with open(OUT_ROOT / "ink3d_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        "# Segmentation-Free 3D Ink Detection Campaign Summary",
        "",
        f"Completed runs: **{len(rows)} / {len(RUNS_3D)}**",
        "",
        "| Run | Crop | Grid | 3D Val BalPR | `fr143` Val BalPR | `343_letters` Val BalPR (ROC) | `500P2_m1` Val BalPR | `0343P` Val BalPR | **Unseen `0009B` BalPR (ROC)** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['name']}` | {r['crop_vx']}^3 | {r['subcube_vx']}vx | {r['val3d_balpr']:.4f} | {r['sheet_fr143_val_balpr']:.4f} | "
            f"{r['sheet_343_val_balpr']:.4f} ({r['sheet_343_val_roc']:.4f}) | {r['sheet_500p2_val_balpr']:.4f} | "
            f"{r['sheet_0343p_val_balpr']:.4f} | **{r['unseen_0009b_balpr']:.4f}** ({r['unseen_0009b_roc']:.4f}) |"
        )
    (OUT_ROOT / "ink3d_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[report-3d] Updated {OUT_ROOT / 'ink3d_summary.md'}", flush=True)


def run_queue(selected: List[str]) -> None:
    CONSOLE_LOGS.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    status_p = CONSOLE_LOGS / "queue_status.json"
    state = {"total": len(selected), "completed": [], "failed": [], "current": None, "started_at": time.time()}

    for idx, name in enumerate(selected, 1):
        if is_done(name):
            print(f"[queue-3d {idx}/{len(selected)}] SKIP {name} (already done)", flush=True)
            state["completed"].append(name)
            status_p.write_text(json.dumps(state, indent=2))
            continue
        state["current"] = name
        status_p.write_text(json.dumps(state, indent=2))
        log_f = CONSOLE_LOGS / f"{name}.log"
        print(f"[queue-3d {idx}/{len(selected)}] START {name} -> {log_f}", flush=True)
        t0 = time.time()
        with open(log_f, "w", encoding="utf-8") as lf:
            proc = subprocess.run(
                [sys.executable, "-u", "-m", "utils.ink3d_campaign", "--run-one", name],
                cwd=str(REPO),
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        dt = (time.time() - t0) / 60.0
        if proc.returncode == 0 and is_done(name):
            print(f"[queue-3d {idx}/{len(selected)}] OK    {name} ({dt:.1f} min)", flush=True)
            state["completed"].append(name)
        else:
            print(f"[queue-3d {idx}/{len(selected)}] FAIL  {name} (exit={proc.returncode}, {dt:.1f} min)", flush=True)
            state["failed"].append(name)
        state["current"] = None
        status_p.write_text(json.dumps(state, indent=2))
        generate_report()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run-one", type=str, default="")
    ap.add_argument("--queue", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    os.chdir(REPO)
    if args.list:
        for i, (n, s) in enumerate(RUNS_3D.items(), 1):
            print(f"{i}. {'DONE' if is_done(n) else 'TODO':4s} {n:32s} {s.desc}")
        return
    if args.smoke:
        sel = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else list(RUNS_3D)
        for n in sel:
            train_and_evaluate_one(n, smoke=True)
        return
    if args.run_one:
        train_and_evaluate_one(args.run_one, smoke=False)
        return
    if args.queue:
        sel = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else list(RUNS_3D)
        run_queue(sel)
        return
    if args.report:
        generate_report()
        return
    ap.print_help()


if __name__ == "__main__":
    main()
