"""Evaluate all saved checkpoints (500, 1000, 1500, 2000) of mix28_257_boot on the PHerc0257 prize sheet.

1. Runs inference in ONE warm Studio GPU session (no repeated NFS cold-starts) for step_000500, step_001000,
   step_001500, and step_002000 on output/prize_a4106ad1-f731-4b8d-8c1c-179df752866d/planes16_front.npy.
2. Saves raw float32 .npy maps plus exact 5841 x 3901 PNGs for each checkpoint in three stretches:
   - gray_r (black ink on white, p1 -> p99.5, matching utils/viz_checkpoints.py)
   - white_on_black_p55 (p55 -> p99.5, matching prizesheet_12_1_studio_ft00500_front_9um.png)
   - rawprob (prob * 255)
3. Renders multi-checkpoint comparison overviews (base + 500 + 1000 + 1500 + 2000) and zoomed comparisons on
   both labelled and unlabelled regions of the sheet, plus metrics.json.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

SHEET = "a4106ad1-f731-4b8d-8c1c-179df752866d"
ALIAS = "20261203120000"

INFER_SNIPPET = """
import sys, time
from pathlib import Path
sys.path = [p for p in sys.path if Path(p or '.').resolve() != Path('/HercUeNet/HercUeNet/utils')]
import numpy as np, torch
from safetensors.torch import load_file
sys.path.insert(0, '/HercUeNet/HercUeNet/utils')
import predict_studio as ps

run_name = sys.argv[1]
steps = [int(x) for x in sys.argv[2].split(',') if x]
repo = Path('/HercUeNet/HercUeNet')
out_dir = repo / 'output' / 'prize_a4106ad1-f731-4b8d-8c1c-179df752866d' / run_name
out_dir.mkdir(parents=True, exist_ok=True)
planes16 = np.load(repo / 'output' / 'prize_a4106ad1-f731-4b8d-8c1c-179df752866d' / 'planes16_front.npy')
model = ps.DeepResidualUNet().eval().to('cuda')

for step in steps:
    ckpt = repo / 'models' / 'studio' / run_name / f'step_{step:06d}.safetensors'
    prob_path = out_dir / f'step_{step:06d}_prob.npy'
    if prob_path.is_file() and prob_path.stat().st_mtime > ckpt.stat().st_mtime:
        print(f'[eval] step_{step:06d}: cached {prob_path}', flush=True)
        continue
    t0 = time.time()
    model.load_state_dict(load_file(str(ckpt), device='cpu'), strict=True)
    prob = ps.predict(model, planes16, device='cuda', batch_size=16, stride=64)
    np.save(prob_path, prob.astype(np.float32))
    print(f'[eval] step_{step:06d}: predicted {prob.shape} in {time.time()-t0:.1f}s -> {prob_path.name}', flush=True)
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mix28_257_boot")
    ap.add_argument("--steps", default="500,1000,1500,2000")
    ap.add_argument("--include-parent-500", action="store_true")
    args = ap.parse_args()
    steps = [int(s) for s in args.steps.split(",") if s]

    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from utils import predict_models
    from utils.fast_figure import colorize

    Image.MAX_IMAGE_PIXELS = None
    studio_py = predict_models.venv_python(REPO / ".venv-studio")
    subprocess.run([studio_py, "-c", INFER_SNIPPET, args.run, args.steps], check=True)

    prize_dir = REPO / "output" / f"prize_{SHEET}"
    out_dir = prize_dir / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    mask = cv2.imread(str(REPO / "masks" / f"{ALIAS}.png"), cv2.IMREAD_GRAYSCALE) > 0
    ink_lbl = cv2.imread(str(REPO / "dilated_inklabels" / f"{ALIAS}.png"), cv2.IMREAD_GRAYSCALE) >= 128
    base_prob = np.load(prize_dir / "studio_base_prob.npy").astype(np.float32)

    maps = [("base (step 0)", "step_000000", base_prob)]
    if args.include_parent_500:
        p500 = np.load(prize_dir / "mix28_257_boot" / "step_000500_prob.npy").astype(np.float32)
        maps.append(("step 500 (mixed)", "parent_step_000500", p500))
    for step in steps:
        p = np.load(out_dir / f"step_{step:06d}_prob.npy").astype(np.float32)
        lbl = f"500 + {step} pure257" if args.include_parent_500 else f"step {step}"
        maps.append((lbl, f"step_{step:06d}", p))

    metrics = {}
    gray_r_panels = []
    wob_panels = []

    for label, stem, prob in maps:
        v = prob[mask]
        in_ink = prob[mask & ink_lbl]
        out_ink = prob[mask & (~ink_lbl)]
        q = np.quantile(v, [0.01, 0.50, 0.55, 0.90, 0.99, 0.995, 1.0])
        metrics[stem] = {
            "label": label,
            "mean": round(float(v.mean()), 4),
            "std": round(float(v.std()), 4),
            "p01": round(float(q[0]), 4),
            "p50": round(float(q[1]), 4),
            "p90": round(float(q[3]), 4),
            "p99": round(float(q[4]), 4),
            "p995": round(float(q[5]), 4),
            "max": round(float(q[6]), 4),
            "frac_gt_0.5": round(float((v > 0.5).mean()), 4),
            "mean_on_labelled_ink": round(float(in_ink.mean()), 4),
            "mean_outside_labelled_ink": round(float(out_ink.mean()), 4),
            "contrast_ink_minus_bg": round(float(in_ink.mean() - out_ink.mean()), 4),
            "corr_with_base": round(float(np.corrcoef(v, base_prob[mask])[0, 1]), 4),
        }

        lo1, hi995 = float(q[0]), float(q[5])
        plain = np.where(mask, np.clip((prob - lo1) / max(hi995 - lo1, 1e-6), 0, 1), np.nan)
        rgb_gr = colorize(plain, "gray_r", (0.78, 0.86, 0.95))

        lo55 = float(q[2])
        wob = np.where(mask, np.rint(np.clip((prob - lo55) / max(hi995 - lo55, 1e-6), 0, 1) * 255).astype(np.uint8), 0)
        raw_u8 = np.where(mask, np.rint(np.clip(prob, 0, 1) * 255).astype(np.uint8), 0)

        if stem not in ("step_000000", "parent_step_000500"):
            cv2.imwrite(str(out_dir / f"{SHEET}_studio_{stem}_gray_r.png"), rgb_gr[..., ::-1])
            cv2.imwrite(str(out_dir / f"{SHEET}_studio_{stem}_white_on_black_p55.png"), wob)
            cv2.imwrite(str(out_dir / f"{SHEET}_studio_{stem}_rawprob.png"), raw_u8)

        # Downsampled 1947x1300 panel for 5-way overview
        vis_w, vis_h = 1947, 1300
        gr_s = cv2.resize(rgb_gr, (vis_w, vis_h), interpolation=cv2.INTER_AREA)
        wb_s = np.repeat(cv2.resize(wob, (vis_w, vis_h), interpolation=cv2.INTER_AREA)[..., None], 3, axis=-1)
        m = metrics[stem]
        title = f"{label}  |  mean={m['mean']:.3f}  >0.5={100*m['frac_gt_0.5']:.1f}%  p99={m['p99']:.3f}  ink/bg={m['mean_on_labelled_ink']:.3f}/{m['mean_outside_labelled_ink']:.3f}"
        for arr_s, bucket, bg_col, fg_col in [(gr_s, gray_r_panels, (255, 255, 255), (0, 0, 0)),
                                              (wb_s, wob_panels, (20, 20, 20), (240, 240, 240))]:
            bar = Image.new("RGB", (vis_w, 38), bg_col)
            ImageDraw.Draw(bar).text((12, 10), title, fill=fg_col)
            bucket.append((np.vstack([np.asarray(bar), arr_s]), stem, rgb_gr, wob))

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)

    # Pack 5 panels into a 2-col x 3-row grid (base, 500 / 1000, 1500 / 2000)
    def save_grid(panels, out_path: Path, pad_val: int):
        pw = panels[0][0].shape[1]
        ph = panels[0][0].shape[0]
        pad = 16
        canvas = np.full((3 * ph + 4 * pad, 2 * pw + 3 * pad, 3), pad_val, dtype=np.uint8)
        coords = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]
        for (tile, _, _, _), (r, c) in zip(panels, coords):
            y = pad + r * (ph + pad)
            x = pad + c * (pw + pad)
            canvas[y:y + ph, x:x + pw] = tile
        Image.fromarray(canvas).save(out_path)
        print(f"[eval] saved {out_path}", flush=True)

    save_grid(gray_r_panels, out_dir / "studio_checkpoints_5way_gray_r.png", 235)
    save_grid(wob_panels, out_dir / "studio_checkpoints_5way_white_on_black.png", 10)

    # Also build a full-res 1:1 zoomed strip comparison across all 5 models (base, 500, 1000, 1500, 2000)
    # Pick 2 regions: one dense labelled region and one mostly-unlabelled region to inspect generalization!
    lbl_dens = cv2.blur((ink_lbl & mask).astype(np.float32), (600, 450))
    unlbl_dens = cv2.blur(((base_prob > 0.75) & mask & (~cv2.dilate(ink_lbl.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(bool))).astype(np.float32), (600, 450))
    cy1, cx1 = np.unravel_index(np.argmax(lbl_dens), lbl_dens.shape)
    cy2, cx2 = np.unravel_index(np.argmax(unlbl_dens), unlbl_dens.shape)
    zoom_rows = []
    for tag, (cy, cx) in [("Labelled region", (cy1, cx1)), ("Unlabelled region (generalization)", (cy2, cx2))]:
        y0 = max(0, min(mask.shape[0] - 520, int(cy) - 260))
        x0 = max(0, min(mask.shape[1] - 720, int(cx) - 360))
        crops = []
        for (lbl, _, _, _), (_, _, full_gr, _) in zip(gray_r_panels, gray_r_panels):
            pass
        for label_txt, (_, _, full_gr, _) in zip([m[0] for m in maps], gray_r_panels):
            sub = full_gr[y0:y0 + 520, x0:x0 + 720]
            bar = Image.new("RGB", (720, 30), (255, 255, 255))
            ImageDraw.Draw(bar).text((8, 7), f"{tag}: {label_txt} [{x0}:{x0+720}, {y0}:{y0+520}]", fill=(0, 0, 0))
            crops.append(np.vstack([np.asarray(bar), sub]))
        row_im = np.hstack([np.hstack([c, np.full((c.shape[0], 8, 3), 220, np.uint8)]) for c in crops])
        zoom_rows.append(row_im)
    zoom_canvas = np.vstack([zoom_rows[0], np.full((14, zoom_rows[0].shape[1], 3), 220, np.uint8), zoom_rows[1]])
    Image.fromarray(zoom_canvas).save(out_dir / "studio_checkpoints_zooms_gray_r.png")
    print(f"[eval] saved {out_dir / 'studio_checkpoints_zooms_gray_r.png'}", flush=True)


if __name__ == "__main__":
    main()
