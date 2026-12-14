"""Studio fine-tuner for PHerc.0257: trains Studio (studio-softloss-20261023-ema.safetensors, 223M)
for 500 steps on the 19 PHerc0257 HerculeX tiles + prizesheet_12_13, with strict 20-voxel exclusions
against prizesheet_12_14_trfix_bot_ext_flatboi_kit (holdout_exclusion_257/).

  python3 finetune_studio_257.py              # setup (if needed) -> stage -> train (500 steps)
  python3 finetune_studio_257.py stage        # system python: stage 16 planes + ink + mask (with 20vx exclusions) -> _ves_tmp/studio_257_data
  .venv-studio/bin/python finetune_studio_257.py train [--steps 2000] [--stop-step 500] [--smoke]
  python3 finetune_studio_257.py --smoke      # stage check + 2-step GPU smoke test

Saves checkpoints to models/studio/studio_257/step_<n>.safetensors (default: step_000500.safetensors).
Expects prizesheet_12_13 drawing at dilated_inklabels/prizesheet_12_13.png (20001 x 7601 px, 255=ink, 0=bg, 127=ignore)
when labelling prizesheet_12_13; if absent, trains on the 19 hx6 tiles alone (still with 20vx exclusions).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA = REPO / "_ves_tmp" / "studio_257_data"
OUT = REPO / "models" / "studio" / "studio_257"
RELEASED = REPO / "models" / "studio" / "studio-softloss-20261023-ema.safetensors"
VENV = REPO / ".venv-studio"
PYTHON = VENV / "bin" / "python"
FIRST_PLANE, PLANES = 5, 16  # flat depth 13 - 8


def _read_label_grayscale(path: Path):
    import cv2
    import numpy as np

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    if raw.ndim == 2:
        return raw
    # Handle RGBA/BGRA: if drawn on transparent background, alpha==0 means background (0)
    if raw.shape[2] == 4:
        alpha = raw[..., 3]
        gray = raw[..., 0].copy()
        gray[alpha < 128] = 0
        return gray
    return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)


def stage_one(alias: str, render: str, label_path: Path, split_masked: bool) -> dict | None:
    import cv2
    import numpy as np
    from utils import final_prize_257, mix6, predict_models
    from utils.dataloader import split_extra_labels

    zarr_path = mix6.zarr_dir() / f"{render}.zarr"
    mask_path = mix6.render_mask_path(render)
    if not (zarr_path.is_dir() and mask_path.is_file() and label_path.is_file()):
        print(f"[stage-257] {alias} ({render}): skipped (missing zarr/mask/label)", flush=True)
        return None

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    label = _read_label_grayscale(label_path)
    if label is None:
        print(f"[stage-257] {alias}: unreadable label {label_path}", flush=True)
        return None

    excl_path = final_prize_257.EXCLUSION_DIR / f"{alias}.png"
    if not excl_path.is_file():
        excl_path = final_prize_257.EXCLUSION_DIR / f"{render}.png"
    if not excl_path.is_file():
        raise FileNotFoundError(f"missing 20vx exclusion mask for {alias} ({render}); run `python3 -m utils.final_prize_257 build`")

    split_file = REPO / "train_masks" / f"{alias}.png"
    if not split_file.is_file():
        split_file = REPO / "train_masks" / f"{render}.png"

    sig = json.dumps({
        "label_sha1": hashlib.sha1(label_path.read_bytes()).hexdigest()[:16],
        "mask_sum": int(mask.sum()),
        "excl_mtime": excl_path.stat().st_mtime_ns,
        "split_mtime": split_file.stat().st_mtime_ns if split_file.is_file() else 0,
        "zarr_mtime": mix6.zarr_mtime(zarr_path),
    })

    folder = DATA / alias
    stamp = folder / "done.json"
    counts = folder / "counts.json"
    if stamp.is_file() and stamp.read_text() == sig and counts.is_file():
        c = json.loads(counts.read_text())
        print(f"[stage-257] {alias} ({render}): up to date (ink={c['ink']:,}, sup={c['supervised']:,})", flush=True)
        return c if c["supervised"] > 0 and c["ink"] > 0 else None

    rows, cols = min(mask.shape[0], label.shape[0]), min(mask.shape[1], label.shape[1])
    if label.shape[:2] != mask.shape[:2]:
        raise ValueError(f"{alias} ({render}): label shape {label.shape[:2]} != mask shape {mask.shape[:2]}")
    mask = mask[:rows, :cols]
    label = label[:rows, :cols]
    ink, extra = split_extra_labels(label)

    if split_masked and split_file.is_file():
        split = cv2.imread(str(split_file), cv2.IMREAD_GRAYSCALE)[:rows, :cols]
        mask = mask & ((split >= 240) | ((split >= 100) & (split <= 143))) & ~extra
    else:
        mask = mask & ~extra

    discard = cv2.imread(str(excl_path), cv2.IMREAD_GRAYSCALE)[:rows, :cols] > 0
    mask = mask & ~discard
    ink = ink & ~discard

    if not mask.any() or not ink.any():
        folder.mkdir(parents=True, exist_ok=True)
        c = {"ink": 0, "supervised": 0}
        counts.write_text(json.dumps(c))
        stamp.write_text(sig)
        print(f"[stage-257] {alias} ({render}): EMPTY after 20vx exclusion", flush=True)
        return None

    vol16 = predict_models.read_volume(zarr_path, FIRST_PLANE, FIRST_PLANE + PLANES)[:, :rows, :cols]
    vol16[:, discard] = 0

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "planes.npy", np.ascontiguousarray(np.clip(vol16, 0, 255).astype(np.uint8)))
    np.save(folder / "ink.npy", ink.astype(np.uint8))
    np.save(folder / "mask.npy", mask.astype(np.uint8))
    c = {"ink": int(ink.sum()), "supervised": int(mask.sum()), "excluded": int(discard.sum())}
    counts.write_text(json.dumps(c))
    stamp.write_text(sig)
    print(f"[stage-257] {alias} ({render}): {rows}x{cols} ink={c['ink']:,} sup={c['supervised']:,} excl={c['excluded']:,}", flush=True)
    return c


def stage() -> dict:
    sys.path.insert(0, str(REPO))
    from utils import final_prize_257, mix6

    final_prize_257.build_all()
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}

    # 1. 19 HerculeX 257 tiles
    tiles_json = REPO / "output" / "hx6_257_labelled" / "tiles.json"
    if tiles_json.is_file():
        for row in json.loads(tiles_json.read_text(encoding="utf-8")):
            alias, render = str(row["alias"]), str(row["render"])
            c = stage_one(alias, render, REPO / "dilated_inklabels" / f"{alias}.png", split_masked=True)
            if c is not None:
                manifest[alias] = {"group": "hx6:0257", "name": render, **c}

    # 2. prizesheet_12_13 (when dilated_inklabels/prizesheet_12_13.png is present)
    label13 = REPO / "dilated_inklabels" / "prizesheet_12_13.png"
    if not label13.is_file():
        label13 = REPO / "dilated_inklabels" / f"{mix6.TRAIN_257_ALIAS}.png"
    if label13.is_file():
        c = stage_one(mix6.TRAIN_257_ALIAS, mix6.TRAIN_257_SHEET, label13, split_masked=False)
        if c is not None:
            manifest[mix6.TRAIN_257_ALIAS] = {"group": "prize_train:0257", "name": mix6.TRAIN_257_SHEET, **c}
    else:
        print(f"[stage-257] note: {REPO / 'dilated_inklabels' / 'prizesheet_12_13.png'} not present yet — staging 19 hx6 tiles only", flush=True)

    (DATA / "manifest.tmp").write_text(json.dumps(manifest, indent=1))
    os.replace(DATA / "manifest.tmp", DATA / "manifest.json")
    print(f"[stage-257] manifest ready: {len(manifest)} sheet(s)", flush=True)
    return manifest


def _crop(array, y: int, x: int, mode: str, np):
    h, w = array.shape[-2:]
    tile = np.asarray(array[..., max(0, y):min(h, y + 128), max(0, x):min(w, x + 128)])
    padding = [(0, 0)] * (tile.ndim - 2) + [(max(0, -y), max(0, y + 128 - h)), (max(0, -x), max(0, x + 128 - w))]
    if any(a or b for a, b in padding):
        tile = np.pad(tile, padding, mode=mode)
    return tile


def train(args) -> None:
    import importlib.util
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    from torch.nn import functional as F

    spec = importlib.util.spec_from_file_location("predict_studio", REPO / "utils" / "predict_studio.py")
    studio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studio)

    manifest = json.loads((DATA / "manifest.json").read_text())
    if not manifest:
        raise SystemExit("[studio-257] no staged sheets in manifest; run stage first")

    groups: dict[str, list[str]] = {}
    for alias, row in manifest.items():
        groups.setdefault(row["group"], []).append(alias)

    # Weight prizesheet_12_13 and hx6 tiles evenly (1:1) when both exist
    names = list(groups)
    probs = np.array([1.0 for _ in names], dtype=float)
    probs /= probs.sum()
    print("[studio-257] training groups: " + ", ".join(f"{g} ({len(groups[g])} sheets, p={p:.2f})" for g, p in zip(names, probs)), flush=True)

    used = [a for aliases in groups.values() for a in aliases]
    sheets = {a: {k: np.load(DATA / a / f"{k}.npy", mmap_mode="r") for k in ("planes", "ink", "mask")} for a in used}

    torch.manual_seed(args.seed)

    class Windows(torch.utils.data.IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            rng = np.random.default_rng([args.seed, info.id if info else 0])
            ink_cache, mask_cache = {}, {}
            while True:
                grp = groups[names[int(rng.choice(len(names), p=probs))]]
                alias = grp[int(rng.integers(len(grp)))]
                sh = sheets[alias]
                h, w = sh["mask"].shape
                if alias not in ink_cache:
                    ys, xs = np.nonzero(sh["ink"][::2, ::2])
                    ink_cache[alias] = (ys * 2, xs * 2)
                ys, xs = ink_cache[alias]
                centre = None
                if len(ys) and rng.random() < args.ink_frac:
                    k = int(rng.integers(len(ys)))
                    centre = (int(ys[k]), int(xs[k]))
                else:
                    for _ in range(20):
                        y, x = int(rng.integers(h)), int(rng.integers(w))
                        if sh["mask"][y, x]:
                            centre = (y, x)
                            break
                    if centre is None:
                        if alias not in mask_cache:
                            mys, mxs = np.nonzero(sh["mask"][::2, ::2])
                            mask_cache[alias] = (mys * 2, mxs * 2)
                        mys, mxs = mask_cache[alias]
                        if len(mys):
                            k = int(rng.integers(len(mys)))
                            centre = (int(mys[k]), int(mxs[k]))
                if centre is None:
                    continue
                dy, dx = (int(v) for v in rng.integers(-args.jitter, args.jitter + 1, 2)) if args.jitter else (0, 0)
                y0, x0 = centre[0] - 64 + dy, centre[1] - 64 + dx
                tile = _crop(sh["planes"], y0, x0, "reflect", np)
                label = _crop(sh["ink"][None], y0, x0, "constant", np)[0, 16:112, 16:112]
                valid = _crop(sh["mask"][None], y0, x0, "constant", np)[0, 16:112, 16:112]
                if not valid.any():
                    continue
                tile = np.clip(tile.astype(np.float32) * rng.uniform(0.92, 1.08) + rng.uniform(-6.0, 6.0), 0.0, 255.0)
                yield (
                    torch.from_numpy(tile / 255.0).unsqueeze(0),
                    torch.from_numpy(label.astype(np.float32)),
                    torch.from_numpy(valid.astype(np.float32)),
                )

    n_workers = 0 if args.smoke else args.workers
    loader = torch.utils.data.DataLoader(
        Windows(),
        batch_size=args.micro_batch,
        num_workers=n_workers,
        prefetch_factor=4 if n_workers > 0 else None,
        persistent_workers=n_workers > 0,
    )

    device = "cuda"
    model = studio.DeepResidualUNet()
    model.load_state_dict(load_file(str(args.init), device="cpu"), strict=True)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)

    total_steps = 2 if args.smoke else min(args.steps, args.stop_step)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    if not args.smoke:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()}, "groups": {g: len(a) for g, a in groups.items()}}, indent=1))

    it = iter(loader)
    t0 = time.time()
    running = []
    for step in range(total_steps):
        for pg in optimizer.param_groups:
            pg["lr"] = lr_at(step)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        accum = 1 if args.smoke else args.accum
        for _ in range(accum):
            tile, label, valid = (t.to(device, non_blocking=True) for t in next(it))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(tile)
            logits = logits[:, 0, 16:112, 16:112].float()
            weight = valid * torch.where(label > 0.5, torch.ones_like(label), torch.full_like(label, args.neg_weight))
            bce = (F.binary_cross_entropy_with_logits(logits, label, reduction="none") * weight).sum() / weight.sum().clamp_min(1.0)
            prob = logits.sigmoid() * valid
            dice = 1.0 - (2.0 * (prob * label).sum() + 1.0) / (prob.sum() + (label * valid).sum() + 1.0)
            loss = bce + 0.25 * dice
            if args.pu_weight > 0:
                pos = valid * (label > 0.5)
                bg = valid * (label < 0.5)
                if pos.sum() > 0 and bg.sum() > 0:
                    nl = F.softplus(logits)
                    ep = (nl * pos).sum() / pos.sum().clamp_min(1.0)
                    eu = (nl * bg).sum() / bg.sum().clamp_min(1.0)
                    loss = loss + args.pu_weight * torch.clamp(eu - args.pu_prior * ep, min=0.0)
            (loss / accum).backward()
            step_loss += float(loss.detach()) / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running.append(step_loss)
        if not args.smoke and ((step + 1) % 20 == 0 or step + 1 == total_steps):
            dt = time.time() - t0
            print(
                f"[studio-257] step {step + 1}/{total_steps} (sched {args.steps}) loss={np.mean(running):.4f} "
                f"lr={lr_at(step):.2e} {dt / (step + 1):.1f}s/step peak={torch.cuda.max_memory_allocated()/2**30:.1f} GiB",
                flush=True,
            )
            running = []
        if not args.smoke and ((step + 1) % args.save_every == 0 or step + 1 == total_steps):
            path = OUT / f"step_{step + 1:06d}.safetensors"
            save_file({k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}, str(path))
            print(f"[studio-257] saved {path}", flush=True)

    if args.smoke:
        print(f"[studio-257 SMOKE OK] steps={total_steps} loss={running[-1]:.4f} peak={torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)


def ensure_studio_setup() -> None:
    """Ensure released Studio weights and .venv-studio exist (self-contained on a fresh clone)."""
    import finetune_studio

    if not RELEASED.is_file() or not finetune_studio.venv_ready():
        if not finetune_studio.venv_ready() and shutil.which("uv") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "uv"], check=True)
        finetune_studio.setup(with_venv=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", nargs="?", default="all", choices=("all", "setup", "stage", "train"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--stop-step", type=int, default=500)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--neg-weight", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", default=str(RELEASED))
    ap.add_argument("--jitter", type=int, default=40)
    ap.add_argument("--pu-weight", type=float, default=0.5)
    ap.add_argument("--pu-prior", type=float, default=0.2)
    ap.add_argument("--ink-frac", type=float, default=0.5)
    ap.add_argument("--out", default="studio_257")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.chdir(REPO)
    global OUT
    OUT = REPO / "models" / "studio" / args.out
    if args.command in ("all", "setup"):
        ensure_studio_setup()
    if args.command in ("all", "stage"):
        stage()
    if args.command == "train":
        train(args)
    elif args.command == "all":
        opts = [a for a in sys.argv[1:] if a != "all"]
        subprocess.run([str(PYTHON), str(Path(__file__)), "train", *opts], check=True)


if __name__ == "__main__":
    main()
