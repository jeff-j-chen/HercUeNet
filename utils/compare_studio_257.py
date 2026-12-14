"""Run inference with the PHerc.257 500-step fine-tuned Studio model on prizesheet257_12_1 and compare against:
  1. Released Studio base (models/studio/studio-softloss-20261023-ema.safetensors)
  2. Prior Studio result (/HercUeNet/HercUeNet/prizesheet_12_1_studio_ft00500_front_9um.png)

Writes:
  - /HercUeNet/HercUeNet/prizesheet_12_1_studio_257_ft00500_front_9um.png  (matched p55..p99.5 white-on-black stretch)
  - output/prizesheet257_12_1/studio_257_ft00500_prob.npy                  (raw float32 probability map)
  - output/prizesheet257_12_1/comparison_2x2.png                           (side-by-side comparison + difference map)
  - output/prizesheet257_12_1/comparison_zooms.png                         (full-resolution 1:1 crops on Greek text lines)
  - output/prizesheet257_12_1/metrics.json                                 (quantitative comparison statistics)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2
import numpy as np
from PIL import Image, ImageDraw
from utils.fast_figure import _font, colorize

Image.MAX_IMAGE_PIXELS = None


def stretch_wb(prob: np.ndarray, mask: np.ndarray, lo_pct: float = 55.0, hi_pct: float = 99.5) -> np.ndarray:
    """White-ink-on-black stretch matching prizesheet_12_1_studio_ft00500_front_9um.png (p55 -> 0, p99.5 -> 255)."""
    vals = prob[mask]
    lo, hi = np.percentile(vals, (lo_pct, hi_pct))
    out = np.clip((prob - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0) * 255.0
    out[~mask] = 0.0
    return np.rint(out).astype(np.uint8)


def stretch_gray_r(prob: np.ndarray, mask: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.5) -> np.ndarray:
    """Standard ensemble_eval.ipynb black-ink-on-white RGB visualization."""
    vals = prob[mask]
    lo, hi = np.percentile(vals, (lo_pct, hi_pct))
    plain = np.where(mask, np.clip((prob - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0), np.nan)
    return colorize(plain, "gray_r", (0.78, 0.86, 0.95))


def map_stats(prob: np.ndarray, mask: np.ndarray) -> dict:
    v = prob[mask]
    res = prob - cv2.GaussianBlur(prob, (0, 0), 24)
    H, W = mask.shape
    phase = (np.arange(H)[:, None] % 64) * np.ones((1, W), int)
    profile = np.array([res[(phase == i) & mask].mean() for i in range(64)])
    return {
        "mean": round(float(v.mean()), 4),
        "std": round(float(v.std()), 4),
        "p50": round(float(np.percentile(v, 50)), 4),
        "p90": round(float(np.percentile(v, 90)), 4),
        "p99": round(float(np.percentile(v, 99)), 4),
        "p99_5": round(float(np.percentile(v, 99.5)), 4),
        "frac_gt_0_5": round(float((v > 0.5).mean()), 4),
        "frac_gt_0_8": round(float((v > 0.8).mean()), 4),
        "contrast_p99_minus_p50": round(float(np.percentile(v, 99) - np.percentile(v, 50)), 4),
        "tile_grid_artifact": round(float(profile.max() - profile.min()), 4),
    }


def captioned(rgb: np.ndarray, title: str, width: int = 1600) -> Image.Image:
    im = Image.fromarray(rgb)
    h = int(round(im.height * width / im.width))
    im = im.resize((width, h), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (width, h + 46), (255, 255, 255))
    out.paste(im, (0, 46))
    ImageDraw.Draw(out).text((10, 8), title, fill=(0, 0, 0), font=_font(26))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(REPO / "models" / "studio" / "mix28_257" / "step_000500.safetensors"))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    out_dir = REPO / "output" / "prizesheet257_12_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    planes_path = out_dir / "planes16_front.npy"
    ft_prob_path = out_dir / "studio_257_ft00500_prob.npy"
    base_prob_path = out_dir / "studio_base_prob.npy"

    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    if not ft_prob_path.is_file() or ft_prob_path.stat().st_mtime < ckpt.stat().st_mtime:
        print(f"[infer] running Studio ({ckpt}) on {planes_path}...", flush=True)
        subprocess.run([
            str(REPO / ".venv-studio" / "bin" / "python"),
            str(REPO / "utils" / "predict_studio.py"),
            "--input", str(planes_path),
            "--output", str(ft_prob_path),
            "--checkpoint", str(ckpt),
            "--batch-size", str(args.batch_size),
        ], check=True)

    ft_prob = np.load(ft_prob_path).astype(np.float32)
    base_prob = np.load(base_prob_path).astype(np.float32)
    mask = cv2.imread(str(REPO / "masks" / "extras" / "prizesheet257_12_1.png"), cv2.IMREAD_GRAYSCALE) > 0
    prior_png = np.array(Image.open(REPO / "prizesheet_12_1_studio_ft00500_front_9um.png")).astype(np.uint8)
    prior_f = prior_png.astype(np.float32) / 255.0

    # Save matched white-on-black PNG next to prior PNG
    ft_wb = stretch_wb(ft_prob, mask, 55.0, 99.5)
    base_wb = stretch_wb(base_prob, mask, 55.0, 99.5)
    root_out_png = REPO / "prizesheet_12_1_studio_257_ft00500_front_9um.png"
    Image.fromarray(ft_wb).save(root_out_png)
    Image.fromarray(ft_wb).save(out_dir / "prizesheet_12_1_studio_257_ft00500_front_9um.png")

    # Compute metrics
    s_base = map_stats(base_prob, mask)
    s_ft = map_stats(ft_prob, mask)
    metrics = {
        "checkpoint": str(ckpt),
        "studio_base": s_base,
        "studio_257_ft00500": s_ft,
        "prior_png_stretched": {
            "mean": round(float(prior_f[mask].mean()), 4),
            "p90": round(float(np.percentile(prior_f[mask], 90)), 4),
            "p99": round(float(np.percentile(prior_f[mask], 99)), 4),
            "frac_gt_0_5": round(float((prior_f[mask] > 0.5).mean()), 4),
        },
        "correlations_on_mask": {
            "r_new_ft_vs_base_raw": round(float(np.corrcoef(ft_prob[mask], base_prob[mask])[0, 1]), 4),
            "r_new_ft_wb_vs_prior_png": round(float(np.corrcoef(ft_wb[mask].astype(float), prior_png[mask].astype(float))[0, 1]), 4),
            "r_base_wb_vs_prior_png": round(float(np.corrcoef(base_wb[mask].astype(float), prior_png[mask].astype(float))[0, 1]), 4),
            "r_new_ft_wb_vs_base_wb": round(float(np.corrcoef(ft_wb[mask].astype(float), base_wb[mask].astype(float))[0, 1]), 4),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)

    # 1. White-on-black 2x2 comparison matching prior PNG convention
    wb_base_rgb = np.repeat(base_wb[..., None], 3, axis=-1)
    wb_prior_rgb = np.repeat(prior_png[..., None], 3, axis=-1)
    wb_ft_rgb = np.repeat(ft_wb[..., None], 3, axis=-1)
    # Difference map (new 257 FT wb - base wb): green/red = stronger in 257 FT, blue/cyan = stronger in base
    diff = (ft_wb.astype(np.float32) - base_wb.astype(np.float32)) / 255.0
    pos = np.clip(diff / 0.6, 0, 1)[..., None]
    neg = np.clip(-diff / 0.6, 0, 1)[..., None]
    diff_rgb = np.clip(245 - pos * np.array([10, 200, 210]) - neg * np.array([210, 130, 10]), 0, 255).astype(np.uint8)
    diff_rgb[~mask] = (25, 30, 40)

    panels = [
        captioned(wb_base_rgb, f"Studio Base (released EMA) — mean={s_base['mean']:.3f}, >0.5={100*s_base['frac_gt_0_5']:.1f}%, p99-p50={s_base['contrast_p99_minus_p50']:.3f}"),
        captioned(wb_prior_rgb, "Prior Studio Result (prizesheet_12_1_studio_ft00500_front_9um.png)"),
        captioned(wb_ft_rgb, f"Studio PHerc.257 FT (step 500, mix28+0846B+257) — mean={s_ft['mean']:.3f}, >0.5={100*s_ft['frac_gt_0_5']:.1f}%, p99-p50={s_ft['contrast_p99_minus_p50']:.3f}"),
        captioned(diff_rgb, "Difference (PHerc.257 FT minus Base; red = strengthened strokes, blue = suppressed speckle)"),
    ]
    pw, ph = panels[0].size
    grid = Image.new("RGB", (pw * 2 + 12, ph * 2 + 12), (255, 255, 255))
    for i, p in enumerate(panels):
        grid.paste(p, ((i % 2) * (pw + 12), (i // 2) * (ph + 12)))
    grid.save(out_dir / "comparison_2x2.png")

    # 2. Standard ensemble_eval.ipynb gray_r (p1..p99.5) side-by-side comparison
    gr_base = stretch_gray_r(base_prob, mask, 1.0, 99.5)
    gr_ft = stretch_gray_r(ft_prob, mask, 1.0, 99.5)
    p_gr = [
        captioned(gr_base, "Studio Base (p1..p99.5 gray_r)"),
        captioned(gr_ft, "Studio PHerc.257 FT step 500 (p1..p99.5 gray_r)"),
    ]
    grid_gr = Image.new("RGB", (p_gr[0].width * 2 + 12, p_gr[0].height), (255, 255, 255))
    grid_gr.paste(p_gr[0], (0, 0))
    grid_gr.paste(p_gr[1], (p_gr[0].width + 12, 0))
    grid_gr.save(out_dir / "comparison_gray_r_1x2.png")

    # 3. Full-resolution 1:1 zoomed crops on 3 text-rich bands of prizesheet257_12_1
    crops_boxes = [
        ("Top-center lines", (550, 1750, 2100, 4300)),
        ("Middle-center lines", (1650, 2950, 1900, 4500)),
        ("Lower-left lines", (2100, 3400, 400, 2900)),
    ]
    zoom_rows = []
    for label_txt, (y0, y1, x0, x1) in crops_boxes:
        c_base = wb_base_rgb[y0:y1, x0:x1]
        c_prior = wb_prior_rgb[y0:y1, x0:x1]
        c_ft = wb_ft_rgb[y0:y1, x0:x1]
        tw = 900
        th = int(round((y1 - y0) * tw / (x1 - x0)))
        row_im = Image.new("RGB", (tw * 3 + 24, th + 42), (255, 255, 255))
        for j, (arr, sub_lbl) in enumerate([(c_base, "Studio Base"), (c_prior, "Prior FT500"), (c_ft, "New PHerc.257 FT500")]):
            im_c = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
            row_im.paste(im_c, (j * (tw + 12), 42))
            ImageDraw.Draw(row_im).text((j * (tw + 12) + 8, 8), f"{label_txt} — {sub_lbl}", fill=(0, 0, 0), font=_font(24))
        zoom_rows.append(row_im)
    tot_zh = sum(r.height + 12 for r in zoom_rows)
    zoom_canvas = Image.new("RGB", (zoom_rows[0].width, tot_zh), (255, 255, 255))
    zy = 0
    for r in zoom_rows:
        zoom_canvas.paste(r, (0, zy))
        zy += r.height + 12
    zoom_canvas.save(out_dir / "comparison_zooms.png")
    print(f"[done] saved {root_out_png}, {out_dir / 'comparison_2x2.png'}, {out_dir / 'comparison_gray_r_1x2.png'}, {out_dir / 'comparison_zooms.png'}", flush=True)


if __name__ == "__main__":
    main()
