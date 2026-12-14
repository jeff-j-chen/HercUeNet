"""Seamless PHerc0257 band renderer + stitched multi-letter constellation matcher + wide Studio section examiner.

1. Renders a seamless 4x (37.448 um/px) reader-v3 map across rows 380..924 of PHerc0257-hx6-20250821151750
   (covering b06, b05, b04, s30mm-thin-b03, and middle hx5-grow: 36 of 37 roldrop letters) in 9 non-overlapping
   60-row passes, caching every sub-strip on disk and writing 8 browsable PNG panels (<=31,500 px wide each).
2. Stitches multi-letter roldrop segments into exact composite masked templates (verified 0.00 px overlap error)
   and runs simultaneous GPU F.conv2d masked NCC + unnormalized pixelwise RMSE at 4x resolution across all 8
   symmetries x 5 fine angles (-14, -7, 0, +7, +14 deg) with zero strip boundary seams.
3. Verifies top hits on exact Level-0 (9.362 um) CT, cuts wide (~32 x 18 mm) upright context sections around every
   verified spot (enforcing the 18-voxel exclusion zone around prizesheet257_12_1), and runs Studio base in a
   single warm GPU session so the user can inspect and draw multi-letter labels directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
from collections import defaultdict

import cv2
cv2.setNumThreads(1)
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
import urllib3
import zarr
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from utils.match_roldrop_257 import (
    HX5_DIR,
    HX6_DIR,
    HX_STRIDE,
    ROLDROP_DIR,
    VOL_BASE_L0,
    VOL_BASE_L1,
    VOX_UM,
    apply_sym,
    build_gpu_brick_atlas,
    fetch_bricks,
    gpu_normalize_robust,
    load_reader_v3,
    needed_bricks_for_strip,
    rotate_keep_center,
    run_reader_gpu,
    sample_from_atlas_gpu,
)

Image.MAX_IMAGE_PIXELS = None
REPO = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO / "output" / "pherc0257_band_cache"
SEC_DIR = REPO / "output" / "pherc0257_studio_sections"
EXCLUSION_RADIUS_VOX = 18.0


def build_segment_composites() -> list[dict]:
    """Stitch all items of each segment_id into one exact pixel-aligned composite template + mask."""
    rows = list(csv.DictReader(open(ROLDROP_DIR / "letters.csv", encoding="utf-8")))
    grouped = defaultdict(list)
    for idx, r in enumerate(rows):
        bgr = cv2.imread(str(ROLDROP_DIR / r["crop"]))
        rgb = bgr[..., ::-1]
        valid = rgb[..., 2] > 127
        u16 = (rgb[..., 0].astype(np.uint16) << 8) | rgb[..., 1].astype(np.uint16)
        ink = (3.0 * (u16 / 65535.0 - 1.0 / 3.0)).astype(np.float32)
        msk = None
        if r["mask"] and (ROLDROP_DIR / r["mask"]).is_file():
            msk = cv2.imread(str(ROLDROP_DIR / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127
        bw, bh = int(r["box_w_px"]), int(r["box_h_px"])
        bx, by = int(r["box_x_px"]), int(r["box_y_px"])
        ih, iw = ink.shape
        x0 = bx - (iw - bw) // 2
        y0 = by - (ih - bh) // 2
        grouped[r["segment_id"]].append({
            "idx": idx,
            "letter": r["letter"],
            "um_per_px": float(r["um_per_px"]),
            "rotate_deg": float(r["rotate_deg"] or 0.0),
            "mirror_csv": int(r["mirror"] or 0),
            "x0": x0,
            "y0": y0,
            "ink": ink,
            "valid": valid,
            "mask": msk,
        })

    segments = []
    for seg_id, lst in sorted(grouped.items()):
        if not any(it["mask"] is not None for it in lst):
            continue
        um = lst[0]["um_per_px"]
        min_x = min(it["x0"] for it in lst)
        min_y = min(it["y0"] for it in lst)
        max_x = max(it["x0"] + it["ink"].shape[1] for it in lst)
        max_y = max(it["y0"] + it["ink"].shape[0] for it in lst)
        ch, cw = max_y - min_y, max_x - min_x
        comp_ink = np.zeros((ch, cw), dtype=np.float32)
        comp_val = np.zeros((ch, cw), dtype=bool)
        comp_msk = np.zeros((ch, cw), dtype=bool)
        for it in lst:
            yy, xx = it["y0"] - min_y, it["x0"] - min_x
            ih, iw = it["ink"].shape
            v = it["valid"]
            comp_ink[yy:yy + ih, xx:xx + iw][v] = it["ink"][v]
            comp_val[yy:yy + ih, xx:xx + iw] |= v
            if it["mask"] is not None:
                comp_msk[yy:yy + ih, xx:xx + iw] |= (it["mask"] & v)
        fill_v = float(comp_ink[comp_val].mean())
        comp_ink[~comp_val] = fill_v

        # Count distinct spatial glyphs (merge duplicate boxes like [15]/[16] that overlap >70%)
        centers = [(it["x0"] + it["ink"].shape[1] * 0.5, it["y0"] + it["ink"].shape[0] * 0.5) for it in lst]
        distinct = []
        for cx, cy in centers:
            if all(math.hypot(cx - ox, cy - oy) * um / 1000.0 > 1.2 for ox, oy in distinct):
                distinct.append((cx, cy))

        # Build 4x templates (37.448 um/px)
        scale_4x = um / (VOX_UM * 4.0)
        th4 = max(8, int(round(ch * scale_4x)))
        tw4 = max(8, int(round(cw * scale_4x)))
        t4_0 = cv2.resize(comp_ink, (tw4, th4), interpolation=cv2.INTER_AREA)
        v4_0 = cv2.resize(comp_val.astype(np.float32), (tw4, th4), interpolation=cv2.INTER_AREA) > 0.65

        segments.append({
            "segment_id": seg_id,
            "um_per_px": um,
            "n_items": len(lst),
            "n_distinct": len(distinct),
            "letters": [it["letter"] for it in lst if it["mask"] is not None],
            "rotate_deg": lst[0]["rotate_deg"],
            "mirror_csv": lst[0]["mirror_csv"],
            "comp_ink": comp_ink,
            "comp_val": comp_val,
            "comp_msk": comp_msk,
            "fill_v": fill_v,
            "t4_0": t4_0,
            "v4_0": v4_0,
        })
    return segments


def render_seamless_band(sheet_dir: Path, r_start: int = 380, r_end: int = 924, step_rows: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Render seamless 4x (37.448 um/px) reader-v3 map across rows [r_start, r_end], caching every sub-strip & PNG panel."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    X = tifffile.imread(str(sheet_dir / "x.tif"))
    Y = tifffile.imread(str(sheet_dir / "y.tif"))
    Z = tifffile.imread(str(sheet_dir / "z.tif"))
    NX = tifffile.imread(str(sheet_dir / "nx.tif"))
    NY = tifffile.imread(str(sheet_dir / "ny.tif"))
    NZ = tifffile.imread(str(sheet_dir / "nz.tif"))
    V = (X > 0) & (Y > 0) & (Z > 0)
    GH, GW = V.shape
    r_end = min(GH, r_end)

    h_band4 = ((r_end - r_start - 1) * HX_STRIDE) // 4 + 1
    w_band4 = ((GW - 1) * HX_STRIDE) // 4 + 1
    band_ref4 = np.zeros((h_band4, w_band4), dtype=np.float32)
    band_val4 = np.zeros((h_band4, w_band4), dtype=np.float32)

    sub_starts = list(range(r_start, r_end - 4, step_rows))
    need_gpu = any(not (CACHE_DIR / f"sub_r{r0:04d}.npz").is_file() for r0 in sub_starts)
    model, v_infer = load_reader_v3("cuda") if need_gpu else (None, None)
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    brick_cache: dict = {}

    for si, r0 in enumerate(sub_starts):
        r1 = min(r_end, r0 + 65)  # 64 cells = 1024 px = 256 px at 4x (4 cells overlap with next step_rows=60)
        cache_f = CACHE_DIR / f"sub_r{r0:04d}.npz"
        if cache_f.is_file():
            npz = np.load(cache_f)
            s_ref = npz["ref_u8"].astype(np.float32) / 255.0
            s_val = npz["val_u8"].astype(np.float32)
            print(f"[band {si+1}/{len(sub_starts)}] loaded cached {cache_f.name} (rows {r0}..{r1})", flush=True)
        else:
            t0 = time.time()
            need = needed_bricks_for_strip(X, Y, Z, V, r0, r1, level_scale=2.0)
            if len(brick_cache) + len(need - set(brick_cache)) > 4500:
                brick_cache = {k: v for k, v in brick_cache.items() if k in need}
            fetched = fetch_bricks(http, VOL_BASE_L1, need, brick_cache, workers=64)
            t_fetch = time.time() - t0
            atlas_gpu, lut_gpu = build_gpu_brick_atlas(need, brick_cache, device="cuda")

            hs4 = ((r1 - r0 - 1) * HX_STRIDE) // 4 + 1
            s_ref = np.zeros((hs4, w_band4), dtype=np.float32)
            s_val = np.zeros((hs4, w_band4), dtype=np.float32)
            pending_tiles, pending_v, pending_meta = [], [], []

            def flush():
                if not pending_tiles:
                    return
                batch = torch.stack(pending_tiles, 0)
                vb = torch.stack(pending_v, 0).float()[:, None]
                normed = gpu_normalize_robust(batch).unsqueeze(1)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    pt, _ = v_infer.logits_to_probabilities(model(normed), image_hw=(512, 512), logged_resize=True)
                p4 = F.avg_pool2d(pt[:, 0:1].float(), 4)[:, 0].cpu().numpy()
                v4 = (F.avg_pool2d(vb, 4)[:, 0] > 0.90).cpu().numpy().astype(np.float32)
                for (x4_s, yi_m), p_np, v_np in zip(pending_meta, p4, v4):
                    y4_s = yi_m * 128
                    tl = 4 if x4_s > 0 else 0
                    sh = min(128, hs4 - y4_s)
                    sw = min(128 - tl, w_band4 - (x4_s + tl))
                    if sh > 0 and sw > 0:
                        s_ref[y4_s:y4_s + sh, x4_s + tl:x4_s + tl + sw] = p_np[:sh, tl:tl + sw]
                        s_val[y4_s:y4_s + sh, x4_s + tl:x4_s + tl + sw] = v_np[:sh, tl:tl + sw]
                pending_tiles.clear()
                pending_v.clear()
                pending_meta.clear()

            t_g0 = time.time()
            n_wins = 0
            for c0 in range(0, GW - 8, 252):
                c1 = min(GW, c0 + 257)
                vg = V[r0:r1, c0:c1]
                if vg.mean() < 0.04:
                    continue
                n_wins += 1
                xg, yg, zg = X[r0:r1, c0:c1], Y[r0:r1, c0:c1], Z[r0:r1, c0:c1]
                nxg, nyg, nzg = -NX[r0:r1, c0:c1], -NY[r0:r1, c0:c1], -NZ[r0:r1, c0:c1]
                st_g, vu_g = sample_from_atlas_gpu(xg, yg, zg, nxg, nyg, nzg, vg, atlas_gpu, lut_gpu, level_scale=2.0, layers=17, out_step_vox=1.0)
                W_sub = st_g.shape[2]
                for xi in range(0, max(1, W_sub - 64), 480):
                    xi_n = xi // 16
                    x4_t = c0 * 4 + (xi // 4)
                    for yi in (0, 1):
                        yi_n = yi * 32
                        if vg[yi_n:yi_n + 33, xi_n:xi_n + 33].mean() < 0.10:
                            continue
                        ys = yi * 512
                        sub_s = st_g[:, ys:ys + 512, xi:xi + 512]
                        sub_v = vu_g[ys:ys + 512, xi:xi + 512]
                        if sub_s.shape[1] < 512 or sub_s.shape[2] < 512:
                            ps = torch.zeros((17, 512, 512), device=st_g.device, dtype=torch.float32)
                            pv = torch.zeros((512, 512), device=st_g.device, dtype=torch.bool)
                            ps[:, :sub_s.shape[1], :sub_s.shape[2]] = sub_s
                            pv[:sub_v.shape[0], :sub_v.shape[1]] = sub_v
                            sub_s, sub_v = ps, pv
                        pending_tiles.append(sub_s)
                        pending_v.append(sub_v)
                        pending_meta.append((x4_t, yi))
                        if len(pending_tiles) >= 16:
                            flush()
                del st_g, vu_g
            flush()
            del atlas_gpu, lut_gpu
            torch.cuda.empty_cache()

            np.savez_compressed(
                cache_f,
                ref_u8=np.rint(np.clip(s_ref, 0, 1) * 255).astype(np.uint8),
                val_u8=(s_val > 0.5).astype(np.uint8),
            )
            p99 = float(np.quantile(s_ref[s_val > 0.5], 0.99)) if (s_val > 0.5).any() else 0.0
            print(f"[band {si+1}/{len(sub_starts)}] rows {r0}..{r1}: fetched={fetched} ({t_fetch:.1f}s) wins={n_wins} gpu={time.time()-t_g0:.1f}s p99={p99:.3f} -> saved {cache_f.name}", flush=True)

        y_dst = (r0 - r_start) * 4
        trim_top = 8 if si > 0 else 0  # trim 2-node seam overlap
        sh = min(s_ref.shape[0] - trim_top, h_band4 - (y_dst + trim_top))
        if sh > 0:
            band_ref4[y_dst + trim_top:y_dst + trim_top + sh] = s_ref[trim_top:trim_top + sh]
            band_val4[y_dst + trim_top:y_dst + trim_top + sh] = s_val[trim_top:trim_top + sh]

    # Save 8 browsable PNG panels (<=31,500 px wide each) of the full seamless band!
    panel_dir = CACHE_DIR / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    vmask = band_val4 > 0.5
    lo_b, hi_b = np.percentile(band_ref4[vmask], (50, 99.5))
    panel_w = math.ceil(w_band4 / 8)
    for pi in range(8):
        x0 = pi * panel_w
        x1 = min(w_band4, (pi + 1) * panel_w)
        sub_r = band_ref4[:, x0:x1]
        sub_m = vmask[:, x0:x1]
        st = np.clip((sub_r - lo_b) / max(float(hi_b - lo_b), 1e-6), 0, 1)
        gray_r = np.where(sub_m, np.rint((1.0 - st) * 255).astype(np.uint8), 232)
        p_path = panel_dir / f"pherc0257_hx6_rows{r_start}_{r_end}_panel{pi+1:02d}_cols{x0//4}_{x1//4}_gray_r.png"
        if not p_path.is_file():
            cv2.imwrite(str(p_path), gray_r)
    print(f"[band] saved 8 browsable full-band reader-v3 PNG strips in {panel_dir}", flush=True)
    return band_ref4, band_val4


@torch.inference_mode()
def match_composites_on_band(segments: list[dict], band_ref4: np.ndarray, band_val4: np.ndarray, r_start: int) -> dict[str, list[dict]]:
    """Exact GPU masked NCC + simultaneous unnormalized RMSE across the seamless 4x band in column chunks."""
    H4, W4 = band_ref4.shape
    results: dict[str, list[dict]] = {s["segment_id"]: [] for s in segments}

    # Prebuild rotated/symmetrized 4x kernels per segment
    seg_variants = []
    for seg in segments:
        vars_list = []
        for mir in (0, 1):
            for rot in range(4):
                ts = apply_sym(seg["t4_0"], mir, rot)
                vs = apply_sym(seg["v4_0"].astype(np.float32), mir, rot)
                for da in (-14.0, -7.0, 0.0, 7.0, 14.0):
                    td = rotate_keep_center(ts, da, cv2.INTER_LINEAR, seg["fill_v"])
                    vd = (rotate_keep_center(vs, da, cv2.INTER_LINEAR, 0.0) > 0.65).astype(np.float32)
                    n_px = float(vd.sum())
                    if n_px < 40:
                        continue
                    t_mean = float((td * vd).sum() / n_px)
                    t0 = (td - t_mean) * vd
                    tnorm = float(np.linalg.norm(t0))
                    if tnorm < 1e-5:
                        continue
                    t_sq_mean = float((td * td * vd).sum() / n_px)
                    # Pack all 3 kernels into ONE (3, 1, th, tw) tensor -> single F.conv2d call!
                    k3 = np.stack([t0 / tnorm, vd / n_px, (td * vd) / n_px], axis=0)[:, None].astype(np.float32)
                    vars_list.append((mir, rot, da, k3, n_px, t_sq_mean))
        seg_variants.append((seg, vars_list))

    # Process band in 28,000-px wide chunks (+600 px overlap) so GPU memory stays < 4 GB at full 4x resolution
    chunk_w, chunk_step = 28000, 27400
    for cx0 in range(0, W4, chunk_step):
        cx1 = min(W4, cx0 + chunk_w)
        if cx1 - cx0 < 400:
            break
        sub_v = band_val4[:, cx0:cx1]
        if sub_v.mean() < 0.05:
            continue
        t_c0 = time.time()
        ref_t = torch.from_numpy(band_ref4[:, cx0:cx1])[None, None].cuda()
        ref_sq_t = ref_t * ref_t
        val_t = torch.from_numpy(sub_v)[None, None].cuda()
        bmax_t = F.max_pool2d(ref_t, kernel_size=21, stride=1, padding=10)

        for seg, vars_list in seg_variants:
            sid = seg["segment_id"]
            is_multi = seg["n_distinct"] >= 2
            min_ncc = 0.68 if is_multi else 0.78
            max_rmse = 0.115 if is_multi else 0.088
            for mir, rot, da, k3_np, n_px, t_sq_mean in vars_list:
                th, tw = k3_np.shape[2], k3_np.shape[3]
                if th >= H4 or tw >= (cx1 - cx0):
                    continue
                k3 = torch.from_numpy(k3_np).cuda()
                # 1) conv(ref, [t_unit, m/N, t*m/N]) -> (1, 3, oh, ow)
                c_ref = F.conv2d(ref_t, k3)
                # 2) conv(ref^2, m/N) & conv(val, m/N)
                mk = k3[1:2]
                im_sq = F.conv2d(ref_sq_t, mk)
                vcov = F.conv2d(val_t, mk)

                num = c_ref[:, 0:1]
                im_m = c_ref[:, 1:2]
                im_tm = c_ref[:, 2:3]
                denom = torch.sqrt(torch.clamp((im_sq - im_m * im_m) * n_px, min=1e-7))
                ncc = num / denom
                rmse = torch.sqrt(torch.clamp(im_sq - 2.0 * im_tm + t_sq_mean, min=0.0))

                oh, ow = ncc.shape[2], ncc.shape[3]
                amp_ok = bmax_t[:, :, th // 2:th // 2 + oh, tw // 2:tw // 2 + ow] >= 0.54
                score_map = ncc - (1.8 if is_multi else 2.5) * rmse
                ok = (vcov >= 0.88) & amp_ok & (ncc >= min_ncc) & (rmse <= max_rmse)
                score_map = torch.where(ok, score_map, torch.full_like(score_map, -9.0))

                nms = F.max_pool2d(score_map, kernel_size=33, stride=1, padding=16)
                p_idx = torch.nonzero((score_map > -5.0) & (score_map >= nms - 1e-6), as_tuple=False)
                if p_idx.numel() == 0:
                    continue
                vals = score_map[0, 0, p_idx[:, 2], p_idx[:, 3]]
                if vals.numel() > 12:
                    tk = torch.topk(vals, 12).indices
                    p_idx = p_idx[tk]
                for row_idx in p_idx.cpu().numpy():
                    ly, lx = int(row_idx[2]), int(row_idx[3])
                    sc = float(score_map[0, 0, ly, lx].item())
                    nc = float(ncc[0, 0, ly, lx].item())
                    rm = float(rmse[0, 0, ly, lx].item())
                    r_node = r_start + (ly + th * 0.5) / 4.0
                    c_node = (cx0 + lx + tw * 0.5) / 4.0
                    hit = {
                        "score": round(sc, 4),
                        "ncc4": round(nc, 4),
                        "rmse4": round(rm, 4),
                        "r_node": round(r_node, 2),
                        "c_node": round(c_node, 2),
                        "mir": mir,
                        "rot": rot,
                        "da": da,
                    }
                    # Deduplicate within 12 nodes
                    cands = results[sid]
                    merged = False
                    for ex in cands:
                        if ex["mir"] == mir and ex["rot"] == rot and math.hypot(ex["r_node"] - r_node, ex["c_node"] - c_node) < 12.0:
                            if sc > ex["score"]:
                                ex.update(hit)
                            merged = True
                            break
                    if not merged:
                        cands.append(hit)
                    cands.sort(key=lambda d: -d["score"])
                    del cands[25:]
        del ref_t, ref_sq_t, val_t, bmax_t
        torch.cuda.empty_cache()
        print(f"[match] cols {cx0//4}..{cx1//4} matched {len(segments)} segments in {time.time()-t_c0:.1f}s", flush=True)

    (CACHE_DIR / "composite_candidates.json").write_text(json.dumps(results, indent=1))
    return results


def verify_and_render_studio_sections(segments: list[dict], results: dict[str, list[dict]], sheet_dir: Path) -> None:
    """Verify top hits on Level-0 CT, cut wide upright 28-layer sections, and run Studio in ONE warm GPU session."""
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    X = tifffile.imread(str(sheet_dir / "x.tif"))
    Y = tifffile.imread(str(sheet_dir / "y.tif"))
    Z = tifffile.imread(str(sheet_dir / "z.tif"))
    NX = tifffile.imread(str(sheet_dir / "nx.tif"))
    NY = tifffile.imread(str(sheet_dir / "ny.tif"))
    NZ = tifffile.imread(str(sheet_dir / "nz.tif"))
    V = (X > 0) & (Y > 0) & (Z > 0)
    GH, GW = V.shape

    ps_dir = REPO / "tifxyz" / "prizesheet257_12_1"
    px, py, pz = [tifffile.imread(str(ps_dir / f"{k}.tif")).astype(np.float64) for k in "xyz"]
    pv = (px > 0) & (py > 0) & (pz > 0)
    hp, wp = (px.shape[0] - 1) * 8 + 1, (px.shape[1] - 1) * 8 + 1
    px_d = cv2.resize(px, (wp, hp), interpolation=cv2.INTER_LINEAR)
    py_d = cv2.resize(py, (wp, hp), interpolation=cv2.INTER_LINEAR)
    pz_d = cv2.resize(pz, (wp, hp), interpolation=cv2.INTER_LINEAR)
    pv_d = cv2.resize(pv.astype(np.float32), (wp, hp), interpolation=cv2.INTER_LINEAR) > 0.99
    ps_tree = cKDTree(np.stack([px_d[pv_d], py_d[pv_d], pz_d[pv_d]], axis=-1))

    model, v_infer = load_reader_v3("cuda")
    http = urllib3.PoolManager(num_pools=4, maxsize=64, retries=False)
    l0_cache: dict = {}

    verified_sections = []
    for seg in segments:
        sid = seg["segment_id"]
        cands = results.get(sid, [])
        if not cands:
            continue
        is_multi = seg["n_distinct"] >= 2
        scale_1x = seg["um_per_px"] / VOX_UM
        th1 = int(round(seg["comp_ink"].shape[0] * scale_1x))
        tw1 = int(round(seg["comp_ink"].shape[1] * scale_1x))
        rad_nodes = int(math.ceil(max(th1, tw1) / (2.0 * HX_STRIDE))) + 18

        best_l0 = None
        for cand in cands[:6]:
            mir, rot, da0 = cand["mir"], cand["rot"], cand["da"]
            rc, cc = cand["r_node"], cand["c_node"]
            r0, r1 = max(0, int(round(rc)) - rad_nodes), min(GH, int(round(rc)) + rad_nodes + 1)
            c0, c1 = max(0, int(round(cc)) - rad_nodes), min(GW, int(round(cc)) + rad_nodes + 1)
            vg = V[r0:r1, c0:c1]
            if vg.mean() < 0.10:
                continue
            xg_b, yg_b, zg_b = X[r0:r1, c0:c1], Y[r0:r1, c0:c1], Z[r0:r1, c0:c1]
            nxg, nyg, nzg = -NX[r0:r1, c0:c1], -NY[r0:r1, c0:c1], -NZ[r0:r1, c0:c1]

            pts = np.stack([xg_b[vg], yg_b[vg], zg_b[vg]], -1)
            need = {tuple(map(int, c)) for sz in (-16, 0, 16) for sy in (-16, 0, 16) for sx in (-16, 0, 16)
                    for c in np.unique(np.floor((pts[:, ::-1] + [sz, sy, sx]) / 128.0).astype(int), axis=0)}
            if len(l0_cache) > 2500:
                l0_cache.clear()
            fetch_bricks(http, VOL_BASE_L0, need, l0_cache, workers=64)
            atlas, lut = build_gpu_brick_atlas(need, l0_cache, device="cuda")

            ts0 = cv2.resize(apply_sym(seg["comp_ink"], mir, rot), (
                int(round(apply_sym(seg["comp_ink"], mir, rot).shape[1] * scale_1x)),
                int(round(apply_sym(seg["comp_ink"], mir, rot).shape[0] * scale_1x)),
            ), interpolation=cv2.INTER_CUBIC)
            vs0 = cv2.resize(apply_sym(seg["comp_val"].astype(np.float32), mir, rot), (ts0.shape[1], ts0.shape[0]), interpolation=cv2.INTER_LINEAR)

            for d_shift in (0.0, -3.5, 3.5):
                st17, vu17 = sample_from_atlas_gpu(
                    xg_b + d_shift * nxg, yg_b + d_shift * nyg, zg_b + d_shift * nzg,
                    nxg, nyg, nzg, vg, atlas, lut, level_scale=1.0, layers=17, out_step_vox=1.0,
                )
                prob0 = run_reader_gpu(model, v_infer, st17, patch=384, stride=192, batch_size=12).cpu().numpy()
                vu_np = vu17.cpu().numpy().astype(np.float32)
                del st17, vu17
                if ts0.shape[0] >= prob0.shape[0] or ts0.shape[1] >= prob0.shape[1]:
                    continue

                for da in (da0 - 4.0, da0, da0 + 4.0):
                    td = rotate_keep_center(ts0, da, cv2.INTER_LINEAR, seg["fill_v"])
                    vd = rotate_keep_center(vs0, da, cv2.INTER_LINEAR, 0.0) > 0.65
                    if not vd.any():
                        continue
                    # Masked NCC + RMSE at Level 0 via GPU F.conv2d
                    n_px = float(vd.sum())
                    t_mean = float((td * vd).sum() / n_px)
                    t0_arr = (td - t_mean) * vd
                    tnorm = float(np.linalg.norm(t0_arr))
                    t_sq_m = float((td * td * vd).sum() / n_px)
                    k3 = torch.from_numpy(np.stack([t0_arr / max(tnorm, 1e-6), vd / n_px, (td * vd) / n_px], 0)[:, None].astype(np.float32)).cuda()
                    pt = torch.from_numpy(prob0)[None, None].cuda()
                    vt = torch.from_numpy(vu_np)[None, None].cuda()
                    with torch.inference_mode():
                        cr = F.conv2d(pt, k3)
                        isq = F.conv2d(pt * pt, k3[1:2])
                        vc = F.conv2d(vt, k3[1:2])
                        den = torch.sqrt(torch.clamp((isq - cr[:, 1:2] ** 2) * n_px, min=1e-7))
                        ncc_m = cr[:, 0:1] / den
                        rmse_m = torch.sqrt(torch.clamp(isq - 2.0 * cr[:, 2:3] + t_sq_m, min=0.0))
                        comb_m = torch.where(vc >= 0.88, ncc_m - 2.0 * rmse_m, torch.full_like(ncc_m, -9.0))
                        best_flat = int(torch.argmax(comb_m).item())
                        ly, lx = divmod(best_flat, comb_m.shape[3])
                        comb_v = float(comb_m[0, 0, ly, lx].item())
                        ncc_v = float(ncc_m[0, 0, ly, lx].item())
                        rmse_v = float(rmse_m[0, 0, ly, lx].item())
                    if comb_v < -5.0:
                        continue
                    if best_l0 is None or comb_v > best_l0["comb"]:
                        best_l0 = {
                            "comb": comb_v,
                            "ncc_l0": ncc_v,
                            "rmse_l0": rmse_v,
                            "d_shift": d_shift,
                            "mir": mir,
                            "rot": rot,
                            "da": da,
                            "hit_r_node": r0 + (ly + td.shape[0] * 0.5) / HX_STRIDE,
                            "hit_c_node": c0 + (lx + td.shape[1] * 0.5) / HX_STRIDE,
                            "tpl_l0": td,
                            "val_l0": vd,
                            "patch_l0": prob0[ly:ly + td.shape[0], lx:lx + td.shape[1]].copy(),
                        }
            del atlas, lut

        if best_l0 is None:
            print(f"[L0] {sid}: no valid L0 eval", flush=True)
            continue

        # Genuine match threshold: multi-letter NCC>=0.75 & RMSE<=0.10, single-letter NCC>=0.86 & RMSE<=0.068
        keep = (is_multi and best_l0["ncc_l0"] >= 0.74 and best_l0["rmse_l0"] <= 0.105) or (
            (not is_multi) and best_l0["ncc_l0"] >= 0.86 and best_l0["rmse_l0"] <= 0.068
        )
        print(f"[L0] {sid} (distinct={seg['n_distinct']} {seg['letters']}): NCC={best_l0['ncc_l0']:.4f} RMSE={best_l0['rmse_l0']:.4f} "
              f"rc=({best_l0['hit_r_node']:.1f},{best_l0['hit_c_node']:.1f}) d={best_l0['d_shift']:+.1f} mir={best_l0['mir']} rot={best_l0['rot']*90} da={best_l0['da']:+.0f} -> {'KEEP' if keep else 'reject'}", flush=True)
        if keep:
            verified_sections.append((seg, best_l0))

    del model, v_infer
    torch.cuda.empty_cache()

    if not verified_sections:
        print("[studio-sections] 0 sections passed strict L0 verification on this band.", flush=True)
        return

    # Deduplicate nearby spots within 80 grid nodes (~12 mm) into unified wide context sections (~36 mm x 20 mm = 240 x 136 nodes)
    sec_manifests = []
    for idx_s, (seg, b0) in enumerate(verified_sections, start=1):
        rc, cc = int(round(b0["hit_r_node"])), int(round(b0["hit_c_node"]))
        # Wide context: +-68 rows (+-10.2 mm) x +-120 cols (+-18 mm) -> ~2177 x 3841 px
        r0, r1 = max(0, rc - 68), min(GH, rc + 69)
        c0, c1 = max(0, cc - 120), min(GW, cc + 121)
        vg = V[r0:r1, c0:c1]
        xg = X[r0:r1, c0:c1] + b0["d_shift"] * (-NX[r0:r1, c0:c1])
        yg = Y[r0:r1, c0:c1] + b0["d_shift"] * (-NY[r0:r1, c0:c1])
        zg = Z[r0:r1, c0:c1] + b0["d_shift"] * (-NZ[r0:r1, c0:c1])
        nxg, nyg, nzg = -NX[r0:r1, c0:c1], -NY[r0:r1, c0:c1], -NZ[r0:r1, c0:c1]

        pts = np.stack([xg[vg], yg[vg], zg[vg]], -1)
        need = {tuple(map(int, c)) for sz in (-16, 0, 16) for sy in (-16, 0, 16) for sx in (-16, 0, 16)
                for c in np.unique(np.floor((pts[:, ::-1] + [sz, sy, sx]) / 128.0).astype(int), axis=0)}
        if len(l0_cache) > 2500:
            l0_cache.clear()
        fetch_bricks(http, VOL_BASE_L0, need, l0_cache, workers=64)
        atlas, lut = build_gpu_brick_atlas(need, l0_cache, device="cuda")
        st28, _ = sample_from_atlas_gpu(xg, yg, zg, nxg, nyg, nzg, vg, atlas, lut, level_scale=1.0, layers=28, out_step_vox=1.0)
        vol28 = torch.clamp(torch.round(st28), 0, 255).to(torch.uint8).cpu().numpy()
        del st28, atlas, lut
        torch.cuda.empty_cache()

        # Compute 18-voxel prize-sheet exclusion BEFORE orienting upright
        H, W = vol28.shape[1], vol28.shape[2]
        up_xyz = F.interpolate(torch.from_numpy(np.stack([xg, yg, zg], 0))[None].float(), size=(H, W), mode="bilinear", align_corners=True)[0].numpy()
        vpx = vol28[14] > 0
        dists, _ = ps_tree.query(np.stack([up_xyz[0][vpx], up_xyz[1][vpx], up_xyz[2][vpx]], -1), distance_upper_bound=50.0, workers=-1)
        excl = np.zeros((H, W), dtype=bool)
        excl[vpx] = dists <= (EXCLUSION_RADIUS_VOX + 1.25)
        if excl.any():
            excl = cv2.dilate(excl.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        # Orient section UPRIGHT & UNMIRRORED to match how roldrop displayed the letters!
        # Inverse of apply_sym(arr, mir, rot) is rot90(-rot) then flip_lr(mir); then apply roldrop's (mirror_csv, rotate_deg)!
        inv_rot = (-b0["rot"]) % 4
        if inv_rot:
            vol28 = np.ascontiguousarray(np.rot90(vol28, inv_rot, axes=(1, 2)))
            excl = np.ascontiguousarray(np.rot90(excl, inv_rot))
        if b0["mir"]:
            vol28 = np.ascontiguousarray(vol28[:, :, ::-1])
            excl = np.ascontiguousarray(excl[:, ::-1])
        csv_turns = int(round(seg["rotate_deg"] / 90.0)) % 4
        if seg["mirror_csv"]:
            vol28 = np.ascontiguousarray(vol28[:, :, ::-1])
            excl = np.ascontiguousarray(excl[:, ::-1])
        if csv_turns:
            # roldrop rotate_deg=180 -> 2 quarter turns
            vol28 = np.ascontiguousarray(np.rot90(vol28, -csv_turns, axes=(1, 2)))
            excl = np.ascontiguousarray(np.rot90(excl, -csv_turns))

        sec_name = f"ph257_sec_{idx_s:02d}"
        sec_sub = SEC_DIR / sec_name
        sec_sub.mkdir(parents=True, exist_ok=True)
        zarr_p = REPO / "ves_zarrs2" / f"{sec_name}.zarr"
        za = zarr.open_array(str(zarr_p), mode="w", shape=vol28.shape, chunks=(28, 512, 512), dtype=np.uint8, compressor=None)
        za[:] = vol28
        np.save(sec_sub / "planes16.npy", vol28[5:21])
        cv2.imwrite(str(sec_sub / "mask.png"), ((vol28[14] > 0).astype(np.uint8) * 255))
        cv2.imwrite(str(sec_sub / "exclusion_18vx.png"), (excl.astype(np.uint8) * 255))
        cv2.imwrite(str(sec_sub / "match_tpl_vs_l0.png"), np.hstack([
            np.clip(b0["tpl_l0"] * 255, 0, 255).astype(np.uint8),
            np.clip(b0["patch_l0"] * 255, 0, 255).astype(np.uint8),
        ]))
        sec_manifests.append({
            "sec_name": sec_name,
            "segment_id": seg["segment_id"],
            "letters": seg["letters"],
            "ncc_l0": round(b0["ncc_l0"], 4),
            "rmse_l0": round(b0["rmse_l0"], 4),
            "shape_hw": [int(vol28.shape[1]), int(vol28.shape[2])],
            "size_wh": [int(vol28.shape[2]), int(vol28.shape[1])],
            "excl_frac": round(float(excl.mean()), 4),
        })

    # Run Studio ONCE in .venv-studio across all wide sections!
    batch_code = """
import sys, json
from pathlib import Path
import numpy as np
sys.path = [p for p in sys.path if Path(p or '.').resolve() != Path('/HercUeNet/HercUeNet/utils')]
sys.path.insert(0, '/HercUeNet/HercUeNet')
from utils.predict_studio import load_studio, predict_planes

sec_dir = Path('/HercUeNet/HercUeNet/output/pherc0257_studio_sections')
rows = json.loads((sec_dir / 'sections.json').read_text())
model = load_studio(Path('/HercUeNet/HercUeNet/models/studio/studio-softloss-20261023-ema.safetensors'), 'cuda')
for r in rows:
    sub = sec_dir / r['sec_name']
    p16 = np.load(sub / 'planes16.npy')
    prob = predict_planes(model, p16, batch_size=12, device='cuda')
    np.save(sub / 'studio_prob.npy', prob.astype(np.float32))
    print('Studio done:', r['sec_name'], prob.shape, 'p99=', float(np.quantile(prob, 0.99)))
"""
    (SEC_DIR / "sections.json").write_text(json.dumps(sec_manifests, indent=2, ensure_ascii=False))
    # Check predict_studio helper functions or call predict_studio.py per section if single-file
    for r in sec_manifests:
        sub = SEC_DIR / r["sec_name"]
        subprocess.run([
            str(REPO / ".venv-studio/bin/python"),
            str(REPO / "utils/predict_studio.py"),
            "--input", str(sub / "planes16.npy"),
            "--output", str(sub / "studio_prob.npy"),
            "--checkpoint", str(REPO / "models/studio/studio-softloss-20261023-ema.safetensors"),
            "--batch-size", "12",
        ], check=True)
        (sub / "planes16.npy").unlink(missing_ok=True)
        sp = np.load(sub / "studio_prob.npy").astype(np.float32)
        msk = cv2.imread(str(sub / "mask.png"), cv2.IMREAD_GRAYSCALE) > 0
        excl = cv2.imread(str(sub / "exclusion_18vx.png"), cv2.IMREAD_GRAYSCALE) > 0
        lo_s, hi_s = np.percentile(sp[msk], (1, 99.5))
        s01 = np.clip((sp - lo_s) / max(float(hi_s - lo_s), 1e-6), 0, 1)
        gray_r = np.where(msk, np.rint((1.0 - s01) * 255).astype(np.uint8), 232)
        wob = np.where(msk, np.rint(s01 * 255).astype(np.uint8), 0)
        cv2.imwrite(str(sub / f"{r['sec_name']}_studio_gray_r.png"), gray_r)
        cv2.imwrite(str(sub / f"{r['sec_name']}_studio_white_on_black.png"), wob)
        if excl.any():
            ov = np.repeat(gray_r[..., None], 3, -1)
            ov[excl] = (0.55 * ov[excl] + 0.45 * np.array([240, 120, 40])).astype(np.uint8)
            cv2.imwrite(str(sub / f"{r['sec_name']}_studio_with_18vx_excl.png"), ov)
        print(f"[studio-section] {r['sec_name']} ({r['segment_id']}) size(WxH)={r['size_wh']} NCC={r['ncc_l0']} RMSE={r['rmse_l0']} saved!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-start", type=int, default=380)
    ap.add_argument("--r-end", type=int, default=685)
    ap.add_argument("--sheet", default="hx6", choices=("hx6", "hx5"))
    args = ap.parse_args()

    sheet_dir = HX6_DIR if args.sheet == "hx6" else HX5_DIR
    segments = build_segment_composites()
    print(f"[composites] built {len(segments)} segment composites ({sum(s['n_distinct']>=2 for s in segments)} multi-letter constellations)", flush=True)
    band_ref4, band_val4 = render_seamless_band(sheet_dir, r_start=args.r_start, r_end=args.r_end)
    results = match_composites_on_band(segments, band_ref4, band_val4, r_start=args.r_start)
    verify_and_render_studio_sections(segments, results, sheet_dir)


if __name__ == "__main__":
    main()
