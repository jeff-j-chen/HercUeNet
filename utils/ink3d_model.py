"""Rule-compliant pure-3D CT ink detection architectures (<= 2.5 mm single-crop input, zero external state).

Rules enforced structurally:
  1. Single 3D crop input (256x256x256 = 2.40 mm at 9.362 um / 2.21 mm at 8.640 um, or 160^3 = 1.50 mm).
  2. 100% crop-local normalization & isotropic O_h-equivariant 3D stem (zero norm_cache, zero mesh, zero scroll IDs).
  3. GroupNorm throughout (batch-size-1 == batch-size-N bit-for-bit, zero cross-sample BatchNorm leakage).
  4. Optional in-crop auxiliary 3D writing-surface & sign-invariant normal-projector (n * n^T) head (explicitly permitted
     intermediate quantity predicted purely from the same crop), gating & orienting the 3D ink head.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _gn(channels: int) -> nn.GroupNorm:
    groups = 8
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class CropLocalIsotropicStem3d(nn.Module):
    """Compute 6 strictly crop-local, O_h-equivariant 3D physical channels from a single raw [0..255] CT crop:
      [0] xn:       crop-foreground standardized CT intensity
      [1] lcn5:     fine 5^3 3D local contrast (~45 um sheet boundary & crackle)
      [2] lcn21:    cascaded 21^3 tent-smoothed 3D local contrast (~195 um sub-stroke scale)
      [3] lcn45:    full stroke-scale ~45^3 (~420 um Greek stroke width!) 3D local contrast
      [4] grad_mag: ||grad_3D(xn)||_2  (SO(3) scalar invariant sheet edge strength)
      [5] lap3d:    6-neighbor 3D Laplacian (SO(3) scalar invariant ridge/void detector)
    """

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x01 = (x_raw.float() * (1.0 / 255.0)).clamp(0.0, 1.0)
            fg = (x01 > 0.08).float()
            fg_sum = fg.sum(dim=(2, 3, 4), keepdim=True)
            has_fg = (fg_sum > 64.0).float()
            cnt = fg_sum.clamp(min=1.0)
            mu = (x01 * fg).sum(dim=(2, 3, 4), keepdim=True) / cnt
            var = (((x01 - mu) ** 2) * fg).sum(dim=(2, 3, 4), keepdim=True) / cnt
            sd = (var + 1e-4).sqrt() * has_fg + 0.20 * (1.0 - has_fg)
            xn = ((x01 - mu * has_fg) / sd).clamp(-4.0, 4.0)

            # Fine 5^3 3D LCN
            p2 = F.pad(xn, (2,) * 6, mode="replicate")
            mu5 = F.avg_pool3d(p2, kernel_size=5, stride=1)
            sd5 = (F.avg_pool3d(p2 * p2, kernel_size=5, stride=1) - mu5 * mu5).clamp(min=1e-4).sqrt()
            lcn5 = ((xn - mu5) / (sd5 + 0.15)).clamp(-4.0, 4.0)

            # Sub-stroke ~21^3 3D contrast
            mu11 = F.avg_pool3d(F.pad(xn, (5,) * 6, mode="replicate"), kernel_size=11, stride=1)
            mu21 = F.avg_pool3d(F.pad(mu11, (5,) * 6, mode="replicate"), kernel_size=11, stride=1)
            lcn21 = (xn - mu21).clamp(-4.0, 4.0)

            # Full Greek stroke-width ~45^3 3D LCN (computed via 4x downsample -> 11^3 pool -> trilinear upsample)
            s = xn.shape[-1]
            if s >= 32:
                ds4 = F.avg_pool3d(xn, kernel_size=4, stride=4)
                mu45_d = F.avg_pool3d(F.pad(ds4, (5,) * 6, mode="replicate"), kernel_size=11, stride=1)
                var45_d = (F.avg_pool3d(F.pad(ds4 * ds4, (5,) * 6, mode="replicate"), kernel_size=11, stride=1) - mu45_d * mu45_d).clamp(min=1e-4)
                mu45 = F.interpolate(mu45_d, size=xn.shape[2:], mode="trilinear", align_corners=False)
                sd45 = F.interpolate(var45_d.sqrt(), size=xn.shape[2:], mode="trilinear", align_corners=False)
                lcn45 = ((xn - mu45) / (sd45 + 0.15)).clamp(-4.0, 4.0)
            else:
                lcn45 = lcn21

            # 3D gradient magnitude & 6-neighbor 3D Laplacian (both 100% O_h-equivariant!)
            p1 = F.pad(xn, (1,) * 6, mode="replicate")
            dz = 0.5 * (p1[:, :, 2:, 1:-1, 1:-1] - p1[:, :, :-2, 1:-1, 1:-1])
            dy = 0.5 * (p1[:, :, 1:-1, 2:, 1:-1] - p1[:, :, 1:-1, :-2, 1:-1])
            dx = 0.5 * (p1[:, :, 1:-1, 1:-1, 2:] - p1[:, :, 1:-1, 1:-1, :-2])
            grad_mag = (dz * dz + dy * dy + dx * dx + 1e-6).sqrt().clamp(0.0, 4.0)
            lap3d = (
                p1[:, :, 2:, 1:-1, 1:-1] + p1[:, :, :-2, 1:-1, 1:-1]
                + p1[:, :, 1:-1, 2:, 1:-1] + p1[:, :, 1:-1, :-2, 1:-1]
                + p1[:, :, 1:-1, 1:-1, 2:] + p1[:, :, 1:-1, 1:-1, :-2]
                - 6.0 * xn
            ).clamp(-4.0, 4.0)

            out = torch.cat([xn, lcn5, lcn21, lcn45, grad_mag, lap3d], dim=1)
        return out.to(x_raw.dtype)


class ResBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, drop: float = 0.0, use_ckpt: bool = False):
        super().__init__()
        self.use_ckpt = bool(use_ckpt)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = _gn(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = _gn(out_ch)
        self.drop = nn.Dropout3d(drop) if drop > 0 else nn.Identity()
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def _impl(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_ckpt and self.training and x.requires_grad:
            return checkpoint(self._impl, x, use_reentrant=False)
        return self._impl(x)


class MedNeXtAdapter3d(nn.Module):
    """5x5x5 isotropic depthwise-separable 3D context block for wide winding-geometry integration."""

    def __init__(self, ch: int, expansion: int = 2):
        super().__init__()
        self.dw = nn.Conv3d(ch, ch, kernel_size=5, padding=2, groups=ch, bias=False)
        self.gn = _gn(ch)
        self.pw1 = nn.Conv3d(ch, ch * expansion, kernel_size=1, bias=True)
        self.pw2 = nn.Conv3d(ch * expansion, ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.gn(self.dw(x))
        h = F.gelu(self.pw1(h))
        return x + self.pw2(h)


class UNet3dBackbone(nn.Module):
    """4-stage isotropic 3D Residual U-Net returning full-res dec1 features."""

    def __init__(
        self,
        in_ch: int,
        chs: Tuple[int, int, int, int] = (32, 64, 128, 256),
        drop: float = 0.05,
        ckpt_level1: bool = False,
        use_mednext: bool = False,
    ):
        super().__init__()
        c1, c2, c3, c4 = chs
        self.out_channels = c1
        self.enc1 = ResBlock3d(in_ch, c1, drop=drop, use_ckpt=ckpt_level1)
        self.enc2 = ResBlock3d(c1, c2, drop=drop, use_ckpt=ckpt_level1)
        self.enc3 = ResBlock3d(c2, c3, drop=drop, use_ckpt=False)
        self.bot = ResBlock3d(c3, c4, drop=drop, use_ckpt=False)
        self.mn3 = MedNeXtAdapter3d(c3) if use_mednext else nn.Identity()
        self.mnb = MedNeXtAdapter3d(c4) if use_mednext else nn.Identity()

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2, bias=False)
        self.dec3 = ResBlock3d(c3 * 2, c3, drop=drop, use_ckpt=False)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2, bias=False)
        self.dec2 = ResBlock3d(c2 * 2, c2, drop=drop, use_ckpt=ckpt_level1)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2, bias=False)
        self.dec1 = ResBlock3d(c1 * 2, c1, drop=drop, use_ckpt=ckpt_level1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool3d(e1, 2))
        e3 = self.mn3(self.enc3(F.max_pool3d(e2, 2)))
        b = self.mnb(self.bot(F.max_pool3d(e3, 2)))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return d1


class AuxSurfaceAndInkHead3d(nn.Module):
    """Self-predicts in-crop 3D writing-surface occupancy + symmetric normal tensor (n*n^T) and uses them
    to orient & gate either a single 3D ink head or regime-decoupled Dual Heads (Head 0 = exposed fragments,
    Head 1 = protected inner scrolls, combined via learned noisy-AND for single-model inference)."""

    def __init__(self, feat_ch: int, use_aux_surface: bool = True, dual_regime_heads: bool = False, drop: float = 0.10):
        super().__init__()
        self.use_aux_surface = bool(use_aux_surface)
        self.dual_regime_heads = bool(dual_regime_heads)
        self.surf_head = nn.Sequential(
            nn.Conv3d(feat_ch, feat_ch // 2, kernel_size=3, padding=1, bias=False),
            _gn(feat_ch // 2),
            nn.SiLU(),
            nn.Conv3d(feat_ch // 2, 7, kernel_size=1, bias=True),  # [0]=surf_logit, [1:7]=outer6
        )
        if self.use_aux_surface:
            self.geom_fuse = nn.Sequential(
                nn.Conv3d(feat_ch + 7, feat_ch, kernel_size=3, padding=1, bias=False),
                _gn(feat_ch),
                nn.SiLU(),
                nn.Dropout3d(drop) if drop > 0 else nn.Identity(),
                nn.Conv3d(feat_ch, feat_ch, kernel_size=3, padding=1, bias=False),
                _gn(feat_ch),
                nn.SiLU(),
            )
        else:
            self.geom_fuse = None

        if self.dual_regime_heads:
            self.frag_refine = ResBlock3d(feat_ch, feat_ch, drop=drop)
            self.frag_ink_out = nn.Conv3d(feat_ch, 1, kernel_size=1, bias=True)
            self.inner_refine = ResBlock3d(feat_ch, feat_ch, drop=drop)
            self.inner_ink_out = nn.Conv3d(feat_ch, 1, kernel_size=1, bias=True)
            self.ink_out = None
        else:
            self.frag_refine = None
            self.frag_ink_out = None
            self.inner_refine = None
            self.inner_ink_out = None
            self.ink_out = nn.Conv3d(feat_ch, 1, kernel_size=1, bias=True)

    def forward(self, feat_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        aux = self.surf_head(feat_grid)
        surf_logit = aux[:, :1]
        raw_o6 = aux[:, 1:]
        diag = F.softmax(raw_o6[:, :3], dim=1)
        offd = torch.tanh(raw_o6[:, 3:])
        outer6_pred = torch.cat([diag, offd], dim=1)

        if self.use_aux_surface and self.geom_fuse is not None:
            # Detach geometry predictions so ink gradients cannot distort surf_head and ink_out cannot coast on surf_logit bias!
            surf_prob = torch.sigmoid(surf_logit.detach())
            base_feat = feat_grid + self.geom_fuse(torch.cat([feat_grid, surf_prob, outer6_pred.detach()], dim=1))
        else:
            base_feat = feat_grid

        if self.dual_regime_heads:
            frag_logit = self.frag_ink_out(self.frag_refine(base_feat))
            inner_logit = self.inner_ink_out(self.inner_refine(base_feat))
            return inner_logit, surf_logit, outer6_pred, frag_logit, inner_logit

        ink_logit = self.ink_out(base_feat)
        return ink_logit, surf_logit, outer6_pred, None, None


def _crop_center_3d(t: torch.Tensor, size: int) -> torch.Tensor:
    s = t.shape[-1]
    if s == size:
        return t
    p = (s - size) // 2
    return t[:, :, p:p + size, p:p + size, p:p + size]


def _lse_pool_3d(voxel_logits: torch.Tensor, bag: int, r_param: torch.Tensor) -> torch.Tensor:
    """3D MIL Log-Sum-Exp pooling of (B, 1, C_s, C_s, C_s) into (B, 1, G, G, G) with G = C_s // bag."""
    B, _, Cs, _, _ = voxel_logits.shape
    G = Cs // bag
    v = voxel_logits.float().reshape(B, 1, G, bag, G, bag, G, bag).permute(0, 1, 2, 4, 6, 3, 5, 7)
    v = v.reshape(B, 1, G, G, G, bag ** 3)
    r = r_param.float().clamp(0.5, 8.0)
    m = float(bag ** 3)
    out = (torch.logsumexp(r * v, dim=-1) - math.log(m)) / r
    return out.to(voxel_logits.dtype)


@dataclass
class Ink3DModelConfig:
    arch: str = "foveated_256_96"  # "foveated_256_96" | "strided_256_128" | "native_160_64"
    crop_size: int = 256
    core_size: int = 64
    subcube: int = 4
    fovea_size: int = 96
    channels: Tuple[int, int, int, int] = (32, 64, 128, 256)
    use_aux_surface: bool = True
    dual_regime_heads: bool = False
    use_mednext: bool = True
    drop: float = 0.05


class SegmentationFreeInk3DNet(nn.Module):
    """Single-model, crop-self-contained 3D ink detector supporting Foveated 256^3, Strided 256^3, and Native 160^3,
    with optional Dual-Regime Heads (Head 0 = exposed fragments, Head 1 = protected inner scrolls, unified at inference
    via learned noisy-AND agreement so exposed-fragment ink representations augment protected ink detection)."""

    def __init__(self, cfg: Ink3DModelConfig):
        super().__init__()
        self.cfg = cfg
        self.stem = CropLocalIsotropicStem3d()
        c1 = cfg.channels[0]
        G = cfg.core_size // cfg.subcube
        self.grid_size = G
        vox_out_ch = 2 if cfg.dual_regime_heads else 1
        self.dual_agree_logits = (
            nn.Parameter(torch.tensor([0.62, 0.0], dtype=torch.float32))
            if cfg.dual_regime_heads else None
        )

        if cfg.arch == "foveated_256_96":
            self.coarse_unet = UNet3dBackbone(6, cfg.channels, drop=cfg.drop, ckpt_level1=False, use_mednext=cfg.use_mednext)
            self.fovea_unet = UNet3dBackbone(6, cfg.channels, drop=cfg.drop, ckpt_level1=True, use_mednext=False)
            self.fovea_voxel_head = nn.Conv3d(c1, vox_out_ch, kernel_size=1, bias=True)
            self.fovea_down = nn.Sequential(
                nn.Conv3d(c1, c1, kernel_size=cfg.subcube, stride=cfg.subcube, bias=False),
                _gn(c1),
                nn.SiLU(),
            )
            self.fuse_grid = ResBlock3d(c1 * 2, c1, drop=cfg.drop)
            self.lse_r = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
            self.head = AuxSurfaceAndInkHead3d(c1, use_aux_surface=cfg.use_aux_surface, dual_regime_heads=cfg.dual_regime_heads)

        elif cfg.arch == "strided_256_128":
            self.stride_stem = nn.Sequential(
                nn.Conv3d(6, c1, kernel_size=3, stride=2, padding=1, bias=False),
                _gn(c1),
                nn.SiLU(),
            )
            self.unet = UNet3dBackbone(c1, cfg.channels, drop=cfg.drop, use_mednext=cfg.use_mednext, ckpt_level1=True)
            pool_k = cfg.subcube // 2
            self.voxel_head = nn.Conv3d(c1, vox_out_ch, kernel_size=1, bias=True)
            self.grid_down = nn.Sequential(
                nn.Conv3d(c1, c1, kernel_size=pool_k, stride=pool_k, bias=False),
                _gn(c1),
                nn.SiLU(),
            )
            self.lse_r = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
            self.head = AuxSurfaceAndInkHead3d(c1, use_aux_surface=cfg.use_aux_surface, dual_regime_heads=cfg.dual_regime_heads)

        elif cfg.arch == "native_160_64":
            self.unet = UNet3dBackbone(6, cfg.channels, drop=cfg.drop, ckpt_level1=True, use_mednext=cfg.use_mednext)
            self.voxel_head = nn.Conv3d(c1, vox_out_ch, kernel_size=1, bias=True)
            self.grid_down = nn.Sequential(
                nn.Conv3d(c1, c1, kernel_size=cfg.subcube, stride=cfg.subcube, bias=False),
                _gn(c1),
                nn.SiLU(),
            )
            self.lse_r = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
            self.head = AuxSurfaceAndInkHead3d(c1, use_aux_surface=cfg.use_aux_surface, dual_regime_heads=cfg.dual_regime_heads)
        else:
            raise ValueError(f"Unknown 3D arch {cfg.arch!r}")

    def _combine_heads(
        self,
        fused_feat: torch.Tensor,
        vox_logits: torch.Tensor,
        bag_sz: int,
    ) -> Dict[str, torch.Tensor]:
        ink_grid, surf_logit, outer6, frag_grid, inner_grid = self.head(fused_feat)
        if not self.cfg.dual_regime_heads:
            lse = _lse_pool_3d(vox_logits, bag_sz, self.lse_r)
            ink_logit = 0.65 * ink_grid + 0.35 * lse
            return {
                "ink_logit": ink_logit,
                "surf_logit": surf_logit,
                "normal_outer6": outer6,
            }

        lse_frag = _lse_pool_3d(vox_logits[:, 0:1], bag_sz, self.lse_r)
        lse_inner = _lse_pool_3d(vox_logits[:, 1:2], bag_sz, self.lse_r)
        frag_logit = 0.65 * frag_grid + 0.35 * lse_frag
        inner_logit = 0.65 * inner_grid + 0.35 * lse_inner

        # Scroll-agnostic single-model output: learned noisy-AND agreement p_inner^w_in * p_frag^w_fr
        w_pair = torch.softmax(self.dual_agree_logits.float(), dim=0)
        p_in = torch.sigmoid(inner_logit.float()).clamp(1e-6, 1.0 - 1e-6)
        p_fr = torch.sigmoid(frag_logit.float()).clamp(1e-6, 1.0 - 1e-6)
        p_agree = (p_in.pow(w_pair[0]) * p_fr.pow(w_pair[1])).clamp(1e-6, 1.0 - 1e-6)
        agree_logit = torch.logit(p_agree).to(inner_logit.dtype)
        return {
            "ink_logit": agree_logit,
            "frag_logit": frag_logit,
            "inner_logit": inner_logit,
            "surf_logit": surf_logit,
            "normal_outer6": outer6,
        }

    def forward_with_aux(self, x_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Single-crop forward pass (strictly self-contained: zero mesh, zero external stats, zero scroll IDs)."""
        cfg = self.cfg
        if cfg.arch == "foveated_256_96":
            coarse_pool = max(1, cfg.crop_size // 64)
            x_coarse_raw = F.avg_pool3d(x_raw, kernel_size=coarse_pool, stride=coarse_pool)
            c_feat_all = self.coarse_unet(self.stem(x_coarse_raw))
            c_core_sz = max(1, cfg.core_size // coarse_pool)
            c_feat_core = _crop_center_3d(c_feat_all, c_core_sz)
            if c_feat_core.shape[-1] != self.grid_size:
                c_feat_core = F.interpolate(
                    c_feat_core, size=(self.grid_size,) * 3, mode="trilinear", align_corners=False,
                )

            x_fov_raw = _crop_center_3d(x_raw, cfg.fovea_size)
            f_stem = self.stem(x_fov_raw)
            if self.training and torch.is_grad_enabled():
                f_stem = f_stem.requires_grad_(True)
            f_feat_all = self.fovea_unet(f_stem)
            f_feat_core = _crop_center_3d(f_feat_all, cfg.core_size)
            f_vox_logits = self.fovea_voxel_head(f_feat_core)
            f_grid = self.fovea_down(f_feat_core)
            fused = self.fuse_grid(torch.cat([c_feat_core, f_grid], dim=1))
            return self._combine_heads(fused, f_vox_logits, cfg.subcube)

        if cfg.arch == "strided_256_128":
            s_in = self.stride_stem(self.stem(x_raw))
            d1 = self.unet(s_in)
            core_s2 = cfg.core_size // 2
            d1_core = _crop_center_3d(d1, core_s2)
            vox_logits = self.voxel_head(d1_core)
            g_feat = self.grid_down(d1_core)
            return self._combine_heads(g_feat, vox_logits, cfg.subcube // 2)

        n_stem = self.stem(x_raw)
        if self.training and torch.is_grad_enabled():
            n_stem = n_stem.requires_grad_(True)
        d1 = self.unet(n_stem)
        d1_core = _crop_center_3d(d1, cfg.core_size)
        vox_logits = self.voxel_head(d1_core)
        g_feat = self.grid_down(d1_core)
        return self._combine_heads(g_feat, vox_logits, cfg.subcube)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(x_raw)["ink_logit"]
