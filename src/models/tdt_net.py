"""Unified TDT-Net dual-stream gated fusion network and decoder-level tidal FiLM."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from src.models.fpn import FPN
from src.models.tdt_backbone import (
    ResidualTidalFiLM,
    TidalResNet18,
    TideHead,
    _load_pretrained_resnet18,
)

VALID_TDT_VARIANTS: Tuple[str, ...] = ("full", "no_tide", "no_gate", "early_concat")
VALID_DECODER_TYPES: Tuple[str, ...] = ("fpn_gn", "unet_gn")
VALID_FILM_SCOPES: Tuple[str, ...] = ("backbone_and_decoder", "decoder_inund_only")

def choose_gn_groups(channels: int, max_groups: int = 8) -> int:
    ch = int(channels)
    for g in range(min(int(max_groups), ch), 0, -1):
        if ch % g == 0:
            return g
    return 1

def freeze_module_batchnorm(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()

@contextmanager
def disable_stochastic_layers(model: nn.Module) -> Iterator[nn.Module]:
    dropout_types = (
        nn.Dropout,
        nn.Dropout2d,
        nn.Dropout3d,
        nn.AlphaDropout,
        nn.modules.dropout._DropoutNd,
    )
    prev_states: List[Tuple[nn.Module, bool]] = []
    for mod in model.modules():
        cls_low = type(mod).__name__.lower()
        is_stoch = (
            isinstance(mod, dropout_types)
            or hasattr(mod, "drop_prob")
            or ("droppath" in cls_low)
        )
        if is_stoch:
            prev_states.append((mod, bool(mod.training)))
            mod.eval()
    try:
        yield model
    finally:
        for mod, was_training in prev_states:
            mod.train(was_training)

def sanitize_frame_and_tide_masks(
    s1: torch.Tensor,
    tide_state: torch.Tensor,
    frame_valid: Optional[torch.Tensor] = None,
    tide_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if s1.ndim != 5:
        raise ValueError(f"Expected s1 shape (B, T, 2, H, W), got {tuple(s1.shape)}")
    b, t = s1.shape[0], s1.shape[1]
    if tide_state.ndim != 3 or tide_state.shape[0] != b or tide_state.shape[1] != t:
        raise ValueError(
            f"Expected tide_state shape ({b}, {t}, D), got {tuple(tide_state.shape)}"
        )

    if frame_valid is None:
        fv = torch.ones((b, t), dtype=torch.bool, device=s1.device)
    else:
        fv = frame_valid.to(device=s1.device, dtype=torch.bool)
        if fv.shape != (b, t):
            raise ValueError(f"Expected frame_valid shape ({b}, {t}), got {tuple(fv.shape)}")

    if tide_valid is None:
        tv = fv
    else:
        tv = tide_valid.to(device=s1.device, dtype=torch.bool) & fv
        if tv.shape != (b, t):
            raise ValueError(f"Expected tide_valid shape ({b}, {t}), got {tuple(tv.shape)}")

    tide_clean = torch.where(tv.unsqueeze(-1), tide_state, torch.zeros_like(tide_state))
    return fv, tv, tide_clean

def sanitize_s2_ref_inputs(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    cond_dim: int = 5,
    s2_ref: Optional[torch.Tensor] = None,
    s2_valid: Optional[torch.Tensor] = None,
    s2_tide_state: Optional[torch.Tensor] = None,
    s2_tide_valid: Optional[torch.Tensor] = None,
    s2_present: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = int(batch_size)
    h = int(height)
    w = int(width)
    cd = int(cond_dim)

    zero_valid_f = torch.zeros((b, 1, h, w), device=device, dtype=dtype)
    zero_tide = torch.zeros((b, cd), device=device, dtype=torch.float32)
    false_b = torch.zeros((b,), device=device, dtype=torch.bool)

    if s2_ref is None:
        return None, zero_valid_f, zero_tide, false_b, false_b

    if s2_ref.ndim != 4 or s2_ref.shape != (b, 6, h, w):
        raise ValueError(f"Expected s2_ref shape ({b}, 6, {h}, {w}), got {tuple(s2_ref.shape)}")

    s2_ref_dev = s2_ref.to(device=device)
    finite_px = torch.isfinite(s2_ref_dev).all(dim=1, keepdim=True)

    if s2_valid is None:
        s2_valid_b = finite_px
    else:
        v_raw = s2_valid.to(device=device)
        if v_raw.ndim == 3:
            v_raw = v_raw.unsqueeze(1)
        if v_raw.shape != (b, 1, h, w):
            raise ValueError(
                f"Expected s2_valid shape ({b}, 1, {h}, {w}), got {tuple(s2_valid.shape)}"
            )
        if v_raw.dtype == torch.bool:
            s2_valid_b = v_raw & finite_px
        else:
            s2_valid_b = (torch.isfinite(v_raw) & (v_raw > 0)) & finite_px

    has_any_valid = s2_valid_b.flatten(1).any(dim=1)
    if s2_present is None:
        pres = has_any_valid
    else:
        p_raw = s2_present.to(device=device)
        if p_raw.shape != (b,):
            raise ValueError(f"Expected s2_present shape ({b},), got {tuple(s2_present.shape)}")
        if p_raw.dtype == torch.bool:
            pres = p_raw & has_any_valid
        else:
            pres = (torch.isfinite(p_raw) & (p_raw > 0)) & has_any_valid

    s2_valid_b = s2_valid_b & pres.view(b, 1, 1, 1)
    s2_valid_f = s2_valid_b.to(dtype=dtype)

    s2_finite = torch.nan_to_num(s2_ref_dev.to(dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
    s2_clean = torch.where(s2_valid_b, s2_finite, torch.zeros_like(s2_finite))

    if s2_tide_state is None:
        s2_tide_clean = zero_tide
        s2_tv = false_b
    else:
        if s2_tide_state.ndim != 2 or s2_tide_state.shape != (b, cd):
            raise ValueError(
                f"Expected s2_tide_state shape ({b}, {cd}), got {tuple(s2_tide_state.shape)}"
            )
        t_dev = s2_tide_state.to(device=device, dtype=torch.float32)
        t_fin = torch.isfinite(t_dev).all(dim=-1)
        if s2_tide_valid is None:
            s2_tv = pres & t_fin
        else:
            if s2_tide_valid.shape != (b,):
                raise ValueError(
                    f"Expected s2_tide_valid shape ({b},), got {tuple(s2_tide_valid.shape)}"
                )
            tv_raw = s2_tide_valid.to(device=device)
            tv_b = tv_raw if tv_raw.dtype == torch.bool else (torch.isfinite(tv_raw) & (tv_raw > 0))
            s2_tv = tv_b & pres & t_fin
        t_safe = torch.nan_to_num(t_dev, nan=0.0, posinf=0.0, neginf=0.0)
        s2_tide_clean = torch.where(s2_tv.unsqueeze(-1), t_safe, torch.zeros_like(t_safe))

    return s2_clean, s2_valid_f, s2_tide_clean, s2_tv, pres

def build_relative_tide_cond(
    tide_clean_v: torch.Tensor,
    tv_v: torch.Tensor,
    s2_tide_clean: torch.Tensor,
    s2_tv: torch.Tensor,
    s2_pres: torch.Tensor,
    batch_idx: torch.Tensor,
) -> torch.Tensor:
    tide_f = tide_clean_v.float()
    tide_fin = torch.isfinite(tide_f).all(dim=-1)
    tv_eff = tv_v.to(device=tide_f.device, dtype=torch.bool) & tide_fin
    tide_safe = torch.where(
        tv_eff.unsqueeze(-1),
        torch.nan_to_num(tide_f, nan=0.0, posinf=0.0, neginf=0.0),
        torch.zeros_like(tide_f),
    )

    s2_tide_v = s2_tide_clean.index_select(0, batch_idx).float()
    s2_tv_v = s2_tv.index_select(0, batch_idx)
    pres_v = s2_pres.index_select(0, batch_idx)

    both_valid = tv_eff & s2_tv_v & pres_v
    delta_h_norm = torch.where(
        both_valid,
        tide_safe[:, 0] - s2_tide_v[:, 0],
        torch.zeros_like(tide_safe[:, 0]),
    )
    pres_cond = (pres_v & s2_tv_v).to(dtype=tide_safe.dtype)
    cond_7d = torch.cat([tide_safe, delta_h_norm.unsqueeze(-1), pres_cond.unsqueeze(-1)], dim=-1)
    return cond_7d.to(dtype=tide_clean_v.dtype)

def empty_model_outputs(
    batch_size: int,
    timesteps: int,
    height: int,
    width: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        "inund_logits": torch.zeros((batch_size, timesteps, height, width), device=device, dtype=torch.float32),
        "zone_logits": torch.zeros((batch_size, 5, height, width), device=device, dtype=torch.float32),
        "hydro_logits": torch.zeros((batch_size, 1, height, width), device=device, dtype=torch.float32),
        "tide_pred": torch.zeros((batch_size, timesteps), device=device, dtype=torch.float32),
        "temporal_weights": torch.zeros((batch_size, timesteps), device=device, dtype=torch.float32),
    }

class GNMultiScaleAggregation(nn.Module):

    def __init__(
        self,
        in_channels: int = 128,
        num_scales: int = 4,
        out_channels: int = 128,
    ) -> None:
        super().__init__()
        self.aggregate = nn.Sequential(
            nn.Conv2d(in_channels * num_scales, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_gn_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, fpn_features: List[torch.Tensor]) -> torch.Tensor:
        target_size = fpn_features[0].shape[2:]
        upsampled = [
            feat
            if feat.shape[2:] == target_size
            else F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            for feat in fpn_features
        ]
        return self.aggregate(torch.cat(upsampled, dim=1))

class GNDecoderHead(nn.Module):

    def __init__(
        self,
        in_channels: int = 128,
        fine_channels: int = 32,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        self.refine_low = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_gn_groups(64), 64),
            nn.SiLU(inplace=True),
        )
        self.up_mid = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_gn_groups(32), 32),
            nn.SiLU(inplace=True),
        )
        fuse_in = 32 + int(fine_channels)
        self.up_full = nn.Sequential(
            nn.Conv2d(fuse_in, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_gn_groups(32), 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        fine_feat: Optional[torch.Tensor],
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        h_out, w_out = target_hw
        x = self.refine_low(x)
        x = F.interpolate(
            x,
            size=(max(h_out // 2, 1), max(w_out // 2, 1)),
            mode="bilinear",
            align_corners=False,
        )
        x = self.up_mid(x)
        if x.shape[2:] != (h_out, w_out):
            x = F.interpolate(x, size=(h_out, w_out), mode="bilinear", align_corners=False)
        if fine_feat is not None:
            x = torch.cat([x, fine_feat], dim=1)
        return self.up_full(x)

class FullResGNHead(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_gn_groups(hidden_channels), hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        if x.shape[2:] != target_hw:
            x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        return self.net(x)

class _GNUnetDecoderBlock(nn.Module):

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        total_in = int(in_channels) + int(skip_channels)
        out_ch = int(out_channels)
        self.conv1 = nn.Sequential(
            nn.Conv2d(total_in, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_gn_groups(out_ch), out_ch),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(choose_gn_groups(out_ch), out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: Optional[torch.Tensor],
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if skip is not None:
            up_hw = skip.shape[2:]
            if x.shape[2:] != up_hw:
                x = F.interpolate(x, size=up_hw, mode="nearest")
            x = torch.cat([x, skip], dim=1)
        elif target_hw is not None and x.shape[2:] != target_hw:
            x = F.interpolate(x, size=target_hw, mode="nearest")
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class GNUnetDecoder(nn.Module):

    def __init__(
        self,
        encoder_channels: Tuple[int, int, int, int, int] = (64, 64, 128, 256, 512),
        decoder_channels: Tuple[int, int, int, int, int] = (256, 128, 64, 32, 16),
    ) -> None:
        super().__init__()
        self.encoder_channels = tuple(int(c) for c in encoder_channels)
        self.decoder_channels = tuple(int(c) for c in decoder_channels)
        c0_ch, c1_ch, c2_ch, c3_ch, c4_ch = self.encoder_channels
        skip_chs = (c3_ch, c2_ch, c1_ch, c0_ch, 0)
        in_chs = (c4_ch,) + self.decoder_channels[:-1]
        self.blocks = nn.ModuleList(
            [
                _GNUnetDecoderBlock(in_ch, sk_ch, out_ch)
                for in_ch, sk_ch, out_ch in zip(in_chs, skip_chs, self.decoder_channels)
            ]
        )

    def forward(
        self,
        enc_feats: List[torch.Tensor],
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        c0, c1, c2, c3, c4 = enc_feats
        skips: Tuple[Optional[torch.Tensor], ...] = (c3, c2, c1, c0, None)
        x = c4
        for idx, (blk, sk) in enumerate(zip(self.blocks, skips)):
            hw = target_hw if idx == len(self.blocks) - 1 else None
            x = blk(x, sk, target_hw=hw)
        return x

def _masked_temporal_amax(
    feat_seq: torch.Tensor,
    frame_valid: torch.Tensor,
    mask_value: float = -1e4,
) -> torch.Tensor:
    b, t = frame_valid.shape
    has_valid = frame_valid.any(dim=1)
    fv_5d = frame_valid.view(b, t, 1, 1, 1)
    feat_f = feat_seq.float()
    masked = torch.where(fv_5d, feat_f, feat_f.new_full((), float(mask_value)))
    amax = masked.amax(dim=1)
    amax = amax * has_valid.view(b, 1, 1, 1).float()
    return amax.to(dtype=feat_seq.dtype)

class MaskedUniformTemporalPool(nn.Module):

    def forward(
        self,
        feat_seq: torch.Tensor,
        frame_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t = frame_valid.shape
        fv_f = frame_valid.float()
        denom = fv_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        weights = (fv_f / denom).float()

        w_5d = weights.to(dtype=feat_seq.dtype).view(b, t, 1, 1, 1)
        mean_pool = (w_5d * feat_seq).sum(dim=1)
        max_pool = _masked_temporal_amax(feat_seq, frame_valid, mask_value=-1e4)
        pooled = mean_pool + 0.25 * max_pool
        return pooled, weights

class MaskedTideTemporalGate(nn.Module):

    def __init__(self, feat_dim: int, cond_dim: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * int(feat_dim) + int(cond_dim), int(hidden_dim)),
            nn.SiLU(inplace=True),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(
        self,
        feat_seq: torch.Tensor,
        cond_seq: torch.Tensor,
        frame_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t = frame_valid.shape
        has_valid = frame_valid.any(dim=1)

        avg_p = feat_seq.mean(dim=(-2, -1))
        max_p = feat_seq.amax(dim=(-2, -1))
        gate_in = torch.cat([avg_p, max_p, cond_seq.to(dtype=feat_seq.dtype)], dim=-1)
        logits = self.net(gate_in).squeeze(-1).float()

        logits = logits.masked_fill(~frame_valid, -1e9)
        weights = torch.softmax(logits, dim=1)
        weights = weights * frame_valid.float()
        denom = weights.sum(dim=1, keepdim=True).clamp(min=1e-12)
        weights = torch.where(has_valid.unsqueeze(1), weights / denom, torch.zeros_like(weights))

        w_5d = weights.to(dtype=feat_seq.dtype).view(b, t, 1, 1, 1)
        weighted_sum = (w_5d * feat_seq).sum(dim=1)
        max_pool = _masked_temporal_amax(feat_seq, frame_valid, mask_value=-1e4)
        pooled = weighted_sum + 0.25 * max_pool
        return pooled, weights

class SAROnlyTDTNet(nn.Module):

    def __init__(
        self,
        variant: str = "full",
        *,
        fpn_channels: int = 128,
        tide_hidden: int = 64,
        cond_dim: int = 5,
        pretrained: bool = True,
        freeze_backbone_bn: bool = True,
        use_tide_head: bool = False,
        decoder_type: str = "fpn_gn",
        film_scope: str = "backbone_and_decoder",
    ) -> None:
        super().__init__()
        if variant not in VALID_TDT_VARIANTS:
            raise ValueError(
                f"Unsupported variant={variant!r}; expected one of {VALID_TDT_VARIANTS}"
            )
        if decoder_type not in VALID_DECODER_TYPES:
            raise ValueError(
                f"Unsupported decoder_type={decoder_type!r}; expected one of {VALID_DECODER_TYPES}"
            )
        if film_scope not in VALID_FILM_SCOPES:
            raise ValueError(
                f"Unsupported film_scope={film_scope!r}; expected one of {VALID_FILM_SCOPES}"
            )
        if str(variant) == "early_concat" and str(film_scope) == "decoder_inund_only":
            raise ValueError(
                "Incompatible configuration: film_scope='decoder_inund_only' requires a strictly "
                "tide-invariant shared encoder, which conflicts with variant='early_concat' "
                "(injects 5 tide channels into conv1)."
            )
        self.variant = str(variant)
        self.decoder_type = str(decoder_type)
        self.film_scope = str(film_scope)
        self.fpn_channels = int(fpn_channels)
        self.cond_dim = int(cond_dim)
        self.freeze_backbone_bn = bool(freeze_backbone_bn)
        self.use_tide_head = bool(use_tide_head) and self.variant != "early_concat"
        self.supports_zone: bool = True
        self.uses_tide_conditioning: bool = self.variant != "no_tide"
        self.supports_s2_ref: bool = False
        self.supports_s2_fallback: bool = False

        backbone_in_ch = 2 + self.cond_dim if self.variant == "early_concat" else 2
        self.backbone = TidalResNet18(
            in_channels=backbone_in_ch,
            sensor="s1",
            pretrained=bool(pretrained),
            cond_dim=self.cond_dim,
            film_hidden=int(tide_hidden),
        )
        if self.variant == "early_concat":
            with torch.no_grad():
                if pretrained:
                    self.backbone.conv1.weight[:, :2].mul_(float(backbone_in_ch) / 2.0)
                self.backbone.conv1.weight[:, 2:].zero_()

        self.tide_head: Optional[nn.Module] = (
            TideHead(in_channels=128, hidden_dim=int(tide_hidden)) if self.use_tide_head else None
        )

        if self.decoder_type == "fpn_gn":
            self.fpn = FPN(in_channels_list=[64, 128, 256, 512], out_channels=self.fpn_channels)
            self.agg = GNMultiScaleAggregation(
                in_channels=self.fpn_channels,
                num_scales=4,
                out_channels=self.fpn_channels,
            )
            self.stem_fine = nn.Sequential(
                nn.Conv2d(2, 32, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(choose_gn_groups(32), 32),
                nn.SiLU(inplace=True),
            )

            self.inund_film = ResidualTidalFiLM(
                channels=self.fpn_channels,
                cond_dim=self.cond_dim,
                hidden_dim=int(tide_hidden),
            )
            self.inund_head: nn.Module = GNDecoderHead(
                in_channels=self.fpn_channels,
                fine_channels=32,
                out_channels=1,
            )

            self.temporal_gate = MaskedTideTemporalGate(
                feat_dim=self.fpn_channels,
                cond_dim=self.cond_dim,
                hidden_dim=int(tide_hidden),
            )
            self.uniform_pool = MaskedUniformTemporalPool()

            self.zone_head: nn.Module = GNDecoderHead(
                in_channels=self.fpn_channels,
                fine_channels=32,
                out_channels=5,
            )
            self.hydro_head: nn.Module = GNDecoderHead(
                in_channels=self.fpn_channels,
                fine_channels=32,
                out_channels=1,
            )
        else:
            dec_channels = 16
            self.unet_decoder = GNUnetDecoder(
                encoder_channels=(64, 64, 128, 256, 512),
                decoder_channels=(256, 128, 64, 32, dec_channels),
            )
            self.inund_film = ResidualTidalFiLM(
                channels=dec_channels,
                cond_dim=self.cond_dim,
                hidden_dim=int(tide_hidden),
            )
            self.inund_head = FullResGNHead(dec_channels, 1, hidden_channels=32)
            self.temporal_gate = MaskedTideTemporalGate(
                feat_dim=dec_channels,
                cond_dim=self.cond_dim,
                hidden_dim=int(tide_hidden),
            )
            self.uniform_pool = MaskedUniformTemporalPool()
            self.zone_head = FullResGNHead(dec_channels, 5, hidden_channels=32)
            self.hydro_head = FullResGNHead(dec_channels, 1, hidden_channels=32)

        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.backbone)

    def train(self, mode: bool = True) -> "SAROnlyTDTNet":
        super().train(mode)
        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.backbone)
        return self

    def _encode_backbone_all_stages(
        self,
        x_backbone: torch.Tensor,
        backbone_cond: Optional[torch.Tensor],
        apply_backbone_film: bool,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        bb = self.backbone
        c0 = bb.relu(bb.bn1(bb.conv1(x_backbone)))
        c1 = bb.layer1(bb.maxpool(c0))
        raw_f2 = bb.layer2(c1)

        use_f = bool(apply_backbone_film and backbone_cond is not None)
        c2 = bb.film2(raw_f2, backbone_cond) if use_f else raw_f2
        raw_f3 = bb.layer3(c2)
        c3 = bb.film3(raw_f3, backbone_cond) if use_f else raw_f3
        raw_f4 = bb.layer4(c3)
        c4 = bb.film4(raw_f4, backbone_cond) if use_f else raw_f4
        return [c0, c1, c2, c3, c4], raw_f2

    def _extract_per_frame_features(
        self,
        s1_v: torch.Tensor,
        cond_v: Optional[torch.Tensor],
        target_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        h, w = target_hw
        apply_backbone_film = (
            self.variant in ("full", "no_gate")
            and self.film_scope == "backbone_and_decoder"
        )

        if self.variant == "early_concat":
            assert cond_v is not None
            cond_map = cond_v.to(dtype=s1_v.dtype).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
            x_backbone = torch.cat([s1_v, cond_map], dim=1)
            backbone_cond = None
        elif self.variant == "no_tide" or (not apply_backbone_film):
            x_backbone = s1_v
            backbone_cond = None
        else:
            assert cond_v is not None
            x_backbone = s1_v
            backbone_cond = cond_v.to(dtype=s1_v.dtype)

        all_feats, raw_f2 = self._encode_backbone_all_stages(
            x_backbone,
            backbone_cond=backbone_cond,
            apply_backbone_film=apply_backbone_film,
        )
        if self.decoder_type == "fpn_gn":
            fpn_feats = self.fpn(all_feats[1:])
            dec_v = self.agg(fpn_feats)
            stem_v: Optional[torch.Tensor] = self.stem_fine(s1_v)
        else:
            dec_v = self.unet_decoder(all_feats, target_hw=(h, w))
            stem_v = None
        return dec_v, stem_v, raw_f2

    def _run_inund_from_features(
        self,
        dec_v: torch.Tensor,
        stem_v: Optional[torch.Tensor],
        cond_v: Optional[torch.Tensor],
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        apply_inund_film = self.variant in ("full", "no_gate")
        if apply_inund_film and cond_v is not None:
            inund_feat_v = self.inund_film(dec_v, cond_v.to(dtype=dec_v.dtype))
        else:
            inund_feat_v = dec_v
        if self.decoder_type == "fpn_gn":
            return self.inund_head(inund_feat_v, stem_v, target_hw=target_hw).squeeze(1)
        return self.inund_head(inund_feat_v, target_hw=target_hw).squeeze(1)

    def forward_inund_only(
        self,
        s1: torch.Tensor,
        tide_state: torch.Tensor,
        frame_valid: Optional[torch.Tensor] = None,
        tide_valid: Optional[torch.Tensor] = None,
        *,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del s2_ref, s2_valid, s2_tide_state, s2_tide_valid, s2_present
        b, t, _, h, w = s1.shape
        fv, _tv, tide_clean = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)

        valid_idx = fv.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return torch.zeros((b, t, h, w), device=s1.device, dtype=torch.float32)

        s1_v = s1.reshape(b * t, 2, h, w).index_select(0, valid_idx)
        cond_v = tide_clean.reshape(b * t, self.cond_dim).index_select(0, valid_idx)

        dec_v, stem_v, _raw_f2 = self._extract_per_frame_features(s1_v, cond_v, target_hw=(h, w))
        inund_v = self._run_inund_from_features(dec_v, stem_v, cond_v, target_hw=(h, w))

        inund_flat = torch.zeros((b * t, h, w), device=s1.device, dtype=torch.float32)
        inund_flat.index_copy_(0, valid_idx, inund_v.float())
        return inund_flat.view(b, t, h, w)

    def forward_inund_pair_fixed_image(
        self,
        s1_1f: torch.Tensor,
        tide_lo: torch.Tensor,
        tide_hi: torch.Tensor,
        *,
        tide_valid_lo: Optional[torch.Tensor] = None,
        tide_valid_hi: Optional[torch.Tensor] = None,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del s2_ref, s2_valid, s2_tide_state, s2_tide_valid, s2_present
        if s1_1f.ndim == 5:
            if s1_1f.shape[1] != 1:
                raise ValueError(f"Expected s1_1f shape (N, 1, 2, H, W) or (N, 2, H, W), got {tuple(s1_1f.shape)}")
            s1_4d = s1_1f[:, 0]
        elif s1_1f.ndim == 4:
            s1_4d = s1_1f
        else:
            raise ValueError(f"Expected 4D/5D s1_1f, got {tuple(s1_1f.shape)}")

        n, _, h, w = s1_4d.shape
        cond_lo = tide_lo[:, 0] if tide_lo.ndim == 3 else tide_lo
        cond_hi = tide_hi[:, 0] if tide_hi.ndim == 3 else tide_hi
        if cond_lo.shape != (n, self.cond_dim) or cond_hi.shape != (n, self.cond_dim):
            raise ValueError(
                f"Expected tide_lo/tide_hi shape ({n}, {self.cond_dim}), "
                f"got {tuple(cond_lo.shape)} and {tuple(cond_hi.shape)}"
            )

        if tide_valid_lo is not None:
            tv_lo = (tide_valid_lo[:, 0] if tide_valid_lo.ndim == 2 else tide_valid_lo).to(
                device=s1_4d.device, dtype=torch.bool
            )
            cond_lo = torch.where(tv_lo.unsqueeze(-1), cond_lo, torch.zeros_like(cond_lo))
        if tide_valid_hi is not None:
            tv_hi = (tide_valid_hi[:, 0] if tide_valid_hi.ndim == 2 else tide_valid_hi).to(
                device=s1_4d.device, dtype=torch.bool
            )
            cond_hi = torch.where(tv_hi.unsqueeze(-1), cond_hi, torch.zeros_like(cond_hi))

        s1_4d = s1_4d.contiguous()
        if n == 0:
            empty = torch.zeros((0, h, w), device=s1_4d.device, dtype=torch.float32)
            return empty, empty.clone()

        if self.film_scope == "decoder_inund_only" and self.variant in ("full", "no_gate"):
            dec_v, stem_v, _raw_f2 = self._extract_per_frame_features(s1_4d, None, target_hw=(h, w))
            z_lo = self._run_inund_from_features(dec_v, stem_v, cond_lo.contiguous(), target_hw=(h, w)).float()
            z_hi = self._run_inund_from_features(dec_v, stem_v, cond_hi.contiguous(), target_hw=(h, w)).float()
            return z_lo, z_hi

        s1_5d = s1_4d.unsqueeze(1)
        z_lo = self.forward_inund_only(s1_5d, cond_lo.contiguous().unsqueeze(1)).squeeze(1)
        z_hi = self.forward_inund_only(s1_5d, cond_hi.contiguous().unsqueeze(1)).squeeze(1)
        return z_lo, z_hi

    def forward(
        self,
        s1: torch.Tensor,
        tide_state: torch.Tensor,
        frame_valid: Optional[torch.Tensor] = None,
        tide_valid: Optional[torch.Tensor] = None,
        *,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        del s2_ref, s2_valid, s2_tide_state, s2_tide_valid, s2_present
        b, t, _, h, w = s1.shape
        fv, _tv, tide_clean = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)

        valid_idx = fv.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return empty_model_outputs(b, t, h, w, s1.device)

        s1_v = s1.reshape(b * t, 2, h, w).index_select(0, valid_idx)
        cond_v = tide_clean.reshape(b * t, self.cond_dim).index_select(0, valid_idx)

        dec_v, stem_v, raw_f2 = self._extract_per_frame_features(s1_v, cond_v, target_hw=(h, w))

        inund_v = self._run_inund_from_features(dec_v, stem_v, cond_v, target_hw=(h, w))
        inund_flat = torch.zeros((b * t, h, w), device=s1.device, dtype=torch.float32)
        inund_flat.index_copy_(0, valid_idx, inund_v.float())
        inund_logits = inund_flat.view(b, t, h, w)

        if self.tide_head is None:
            tide_pred = torch.zeros((b, t), device=s1.device, dtype=torch.float32)
        else:
            tide_v = self.tide_head(raw_f2).float()
            tide_flat = torch.zeros((b * t,), device=s1.device, dtype=torch.float32)
            tide_flat.index_copy_(0, valid_idx, tide_v)
            tide_pred = tide_flat.view(b, t)

        _, d_dec, hd, wd = dec_v.shape
        dec_flat = torch.zeros((b * t, d_dec, hd, wd), device=s1.device, dtype=dec_v.dtype)
        dec_flat.index_copy_(0, valid_idx, dec_v)
        dec_seq = dec_flat.view(b, t, d_dec, hd, wd)

        use_gate = (self.variant == "full") and (self.film_scope == "backbone_and_decoder")
        if use_gate:
            f_static, temporal_weights = self.temporal_gate(dec_seq, tide_clean, fv)
        else:
            f_static, temporal_weights = self.uniform_pool(dec_seq, fv)

        if self.decoder_type == "fpn_gn":
            assert stem_v is not None
            batch_ids = valid_idx // t
            stem_static = torch.zeros((b, stem_v.shape[1], h, w), device=s1.device, dtype=stem_v.dtype)
            stem_static.index_add_(0, batch_ids, stem_v)
            valid_counts = fv.sum(dim=1).clamp(min=1).to(dtype=stem_v.dtype).view(b, 1, 1, 1)
            stem_static = stem_static / valid_counts

            zone_logits = self.zone_head(f_static, stem_static, target_hw=(h, w)).float()
            hydro_logits = self.hydro_head(f_static, stem_static, target_hw=(h, w)).float()
        else:
            zone_logits = self.zone_head(f_static, target_hw=(h, w)).float()
            hydro_logits = self.hydro_head(f_static, target_hw=(h, w)).float()

        return {
            "inund_logits": inund_logits,
            "zone_logits": zone_logits,
            "hydro_logits": hydro_logits,
            "tide_pred": tide_pred,
            "temporal_weights": temporal_weights.float(),
        }

class S1ResNet18Encoder(nn.Module):

    def __init__(
        self,
        *,
        pretrained: bool = True,
        freeze_backbone_bn: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = 2
        self.out_channels: Tuple[int, int, int, int, int] = (64, 64, 128, 256, 512)
        self.freeze_backbone_bn = bool(freeze_backbone_bn)

        base = _load_pretrained_resnet18() if pretrained else resnet18(weights=None)
        new_conv = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                rgb_mean = base.conv1.weight.data.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(rgb_mean.repeat(1, 2, 1, 1) * 0.5)
        else:
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")

        self.conv1 = new_conv
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self)

    def train(self, mode: bool = True) -> "S1ResNet18Encoder":
        super().train(mode)
        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self)
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c0 = self.relu(self.bn1(self.conv1(x)))
        c1 = self.layer1(self.maxpool(c0))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return [c0, c1, c2, c3, c4]

class S2ResNet18Encoder(nn.Module):

    def __init__(
        self,
        *,
        pretrained: bool = True,
        freeze_backbone_bn: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = 7
        self.out_channels: Tuple[int, int, int, int, int] = (64, 64, 128, 256, 512)
        self.freeze_backbone_bn = bool(freeze_backbone_bn)

        base = _load_pretrained_resnet18() if pretrained else resnet18(weights=None)
        new_conv = nn.Conv2d(7, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            rgb_w = base.conv1.weight.data
            rgb_mean = rgb_w.mean(dim=1, keepdim=True)
            with torch.no_grad():
                new_conv.weight[:, [2, 1, 0]] = 0.5 * rgb_w
                new_conv.weight[:, [3, 4, 5]] = 0.5 * rgb_mean.repeat(1, 3, 1, 1) / 3.0
                new_conv.weight[:, 6].zero_()
        else:
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
            with torch.no_grad():
                new_conv.weight[:, 6].zero_()

        self.conv1 = new_conv
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self)

    def train(self, mode: bool = True) -> "S2ResNet18Encoder":
        super().train(mode)
        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self)
        return self

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            o0 = self.relu(self.bn1(self.conv1(xf)))
            o1 = self.layer1(self.maxpool(o0))
            o2 = self.layer2(o1)
            o3 = self.layer3(o2)
            o4 = self.layer4(o3)
        return [o0, o1, o2, o3, o4]

class GatedCrossModalFusion(nn.Module):

    def __init__(
        self,
        channels: Tuple[int, int, int, int, int] = (64, 64, 128, 256, 512),
    ) -> None:
        super().__init__()
        self.channels = tuple(int(c) for c in channels)
        proj_list: List[nn.Module] = []
        gate_list: List[nn.Module] = []
        for ch in self.channels:
            proj_list.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch, kernel_size=1, bias=False),
                    nn.GroupNorm(choose_gn_groups(ch), ch),
                )
            )
            mid_ch = max(ch // 4, 16)
            gate_list.append(
                nn.Sequential(
                    nn.Conv2d(2 * ch + 1, mid_ch, kernel_size=1, bias=False),
                    nn.GroupNorm(choose_gn_groups(mid_ch), mid_ch),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(mid_ch, ch, kernel_size=1, bias=True),
                )
            )
        self.proj_blocks = nn.ModuleList(proj_list)
        self.gate_blocks = nn.ModuleList(gate_list)

    def forward(
        self,
        s1_feats: List[torch.Tensor],
        s2_feats: List[torch.Tensor],
        s2_valid_f: torch.Tensor,
        s2_present: torch.Tensor,
        batch_idx: torch.Tensor,
        *,
        active_b_idx: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        b = int(s2_valid_f.shape[0])
        frame_has_s2 = s2_present.index_select(0, batch_idx)
        if not bool(frame_has_s2.any().item()):
            return s1_feats

        active_f = frame_has_s2.nonzero(as_tuple=False).squeeze(-1)
        all_frames_active = int(active_f.numel()) == int(batch_idx.shape[0])

        if active_b_idx is not None:
            b_to_pos = torch.full((b,), -1, device=s2_valid_f.device, dtype=torch.long)
            b_to_pos[active_b_idx] = torch.arange(
                int(active_b_idx.numel()), device=s2_valid_f.device, dtype=torch.long
            )
            s2_v_src_fp32 = s2_valid_f.index_select(0, active_b_idx).float()
            mapped_b = b_to_pos.index_select(
                0, batch_idx if all_frames_active else batch_idx.index_select(0, active_f)
            )
        else:
            s2_v_src_fp32 = s2_valid_f.float() * s2_present.float().view(b, 1, 1, 1)
            mapped_b = batch_idx if all_frames_active else batch_idx.index_select(0, active_f)

        fused: List[torch.Tensor] = []
        for c_s, o_s, proj_s, gate_s in zip(s1_feats, s2_feats, self.proj_blocks, self.gate_blocks):
            h_s, w_s = c_s.shape[2], c_s.shape[3]
            m_s_fp32 = F.interpolate(s2_v_src_fp32, size=(h_s, w_s), mode="area")
            m_s_f_fp32 = m_s_fp32.index_select(0, mapped_b)
            m_s_f = m_s_f_fp32.to(dtype=c_s.dtype)

            o_proj = proj_s(o_s)
            o_proj_f = o_proj.index_select(0, mapped_b).to(dtype=c_s.dtype)
            c_s_f = c_s if all_frames_active else c_s.index_select(0, active_f)

            gate_in = torch.cat([c_s_f, o_proj_f, m_s_f], dim=1)
            gate = torch.sigmoid(gate_s(gate_in)) * m_s_f
            f_s_act = torch.where(m_s_f_fp32 > 0.0, c_s_f + gate * o_proj_f, c_s_f)
            if all_frames_active:
                fused.append(f_s_act)
            else:
                f_s = c_s.clone()
                f_s.index_copy_(0, active_f, f_s_act)
                fused.append(f_s)
        return fused

class UnifiedTDTNet(nn.Module):

    def __init__(
        self,
        use_s2: bool = True,
        use_tide: bool = True,
        film_scope: str = "decoder_inund_only",
        pretrained: bool = True,
        freeze_backbone_bn: bool = True,
        cond_dim: int = 5,
        tide_hidden: int = 64,
    ) -> None:
        super().__init__()
        if film_scope not in VALID_FILM_SCOPES:
            raise ValueError(
                f"Unsupported film_scope={film_scope!r}; expected one of {VALID_FILM_SCOPES}"
            )
        self.use_s2 = bool(use_s2)
        self.use_tide = bool(use_tide)
        self.film_scope = str(film_scope)
        self.cond_dim = int(cond_dim)
        self.inund_cond_dim = self.cond_dim + 2
        self.freeze_backbone_bn = bool(freeze_backbone_bn)

        self.supports_zone: bool = True
        self.uses_tide_conditioning: bool = bool(self.use_tide)
        self.supports_s2_ref: bool = bool(self.use_s2)
        self.supports_s2_fallback: bool = bool(self.use_s2)

        if self.film_scope == "decoder_inund_only" or (not self.use_tide):
            self.s1_backbone: nn.Module = S1ResNet18Encoder(
                pretrained=bool(pretrained),
                freeze_backbone_bn=self.freeze_backbone_bn,
            )
            self._s1_has_film = False
        else:
            self.s1_backbone = TidalResNet18(
                in_channels=2,
                sensor="s1",
                pretrained=bool(pretrained),
                cond_dim=self.cond_dim,
                film_hidden=int(tide_hidden),
            )
            self._s1_has_film = True

        self.s2_backbone: Optional[S2ResNet18Encoder] = (
            S2ResNet18Encoder(
                pretrained=bool(pretrained),
                freeze_backbone_bn=self.freeze_backbone_bn,
            )
            if self.use_s2
            else None
        )
        self.fusion: Optional[GatedCrossModalFusion] = (
            GatedCrossModalFusion(channels=(64, 64, 128, 256, 512))
            if self.use_s2
            else None
        )

        dec_channels = 16
        self.unet_decoder = GNUnetDecoder(
            encoder_channels=(64, 64, 128, 256, 512),
            decoder_channels=(256, 128, 64, 32, dec_channels),
        )
        self.inund_film: Optional[ResidualTidalFiLM] = (
            ResidualTidalFiLM(
                channels=dec_channels,
                cond_dim=self.inund_cond_dim,
                hidden_dim=int(tide_hidden),
            )
            if self.use_tide
            else None
        )
        self.uniform_pool = MaskedUniformTemporalPool()
        self.inund_head = FullResGNHead(dec_channels, 1, hidden_channels=32)
        self.zone_head = FullResGNHead(dec_channels, 5, hidden_channels=32)
        self.hydro_head = FullResGNHead(dec_channels, 1, hidden_channels=32)

        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.s1_backbone)
            if self.s2_backbone is not None:
                freeze_module_batchnorm(self.s2_backbone)

    def train(self, mode: bool = True) -> "UnifiedTDTNet":
        super().train(mode)
        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.s1_backbone)
            if self.s2_backbone is not None:
                freeze_module_batchnorm(self.s2_backbone)
        return self

    def _encode_s1_stages(
        self,
        s1_v: torch.Tensor,
        backbone_cond: Optional[torch.Tensor],
    ) -> List[torch.Tensor]:
        if not self._s1_has_film:
            return self.s1_backbone(s1_v)
        bb = self.s1_backbone
        assert isinstance(bb, TidalResNet18)
        c0 = bb.relu(bb.bn1(bb.conv1(s1_v)))
        c1 = bb.layer1(bb.maxpool(c0))
        raw_f2 = bb.layer2(c1)
        use_f = bool(backbone_cond is not None)
        cond_d = backbone_cond.to(dtype=raw_f2.dtype) if use_f else None
        c2 = bb.film2(raw_f2, cond_d) if use_f else raw_f2
        raw_f3 = bb.layer3(c2)
        c3 = bb.film3(raw_f3, cond_d) if use_f else raw_f3
        raw_f4 = bb.layer4(c3)
        c4 = bb.film4(raw_f4, cond_d) if use_f else raw_f4
        return [c0, c1, c2, c3, c4]

    def _extract_decoded_features(
        self,
        s1_v: torch.Tensor,
        batch_size: int,
        target_hw: Tuple[int, int],
        batch_idx: torch.Tensor,
        backbone_cond: Optional[torch.Tensor],
        *,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, w = target_hw
        s1_feats = self._encode_s1_stages(s1_v, backbone_cond=backbone_cond)

        if self.use_s2:
            assert self.s2_backbone is not None and self.fusion is not None
            s2_clean, s2_valid_f, s2_tide_clean, s2_tv, s2_pres = sanitize_s2_ref_inputs(
                batch_size,
                h,
                w,
                s1_v.device,
                s1_v.dtype,
                cond_dim=self.cond_dim,
                s2_ref=s2_ref,
                s2_valid=s2_valid,
                s2_tide_state=s2_tide_state,
                s2_tide_valid=s2_tide_valid,
                s2_present=s2_present,
            )
            active_b = s2_pres.nonzero(as_tuple=False).squeeze(-1)
            if s2_clean is not None and active_b.numel() > 0:
                s2_in_p = torch.cat([s2_clean, s2_valid_f], dim=1).index_select(0, active_b).contiguous()
                s2_feats_p = self.s2_backbone(s2_in_p)
                enc_feats = self.fusion(
                    s1_feats,
                    s2_feats_p,
                    s2_valid_f,
                    s2_pres,
                    batch_idx,
                    active_b_idx=active_b,
                )
            else:
                enc_feats = s1_feats
        else:
            enc_feats = s1_feats
            s2_tide_clean = torch.zeros((batch_size, self.cond_dim), device=s1_v.device, dtype=torch.float32)
            s2_tv = torch.zeros((batch_size,), device=s1_v.device, dtype=torch.bool)
            s2_pres = torch.zeros((batch_size,), device=s1_v.device, dtype=torch.bool)

        dec_v = self.unet_decoder(enc_feats, target_hw=(h, w))
        return dec_v, s2_tide_clean, s2_tv, s2_pres

    def _run_inund_head(
        self,
        dec_v: torch.Tensor,
        tide_clean_v: torch.Tensor,
        tv_v: torch.Tensor,
        s2_tide_clean: torch.Tensor,
        s2_tv: torch.Tensor,
        s2_pres: torch.Tensor,
        batch_idx: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        if self.use_tide and self.inund_film is not None:
            cond_inund = build_relative_tide_cond(
                tide_clean_v,
                tv_v,
                s2_tide_clean,
                s2_tv,
                s2_pres,
                batch_idx,
            )
            inund_feat_v = self.inund_film(dec_v, cond_inund.to(dtype=dec_v.dtype))
        else:
            inund_feat_v = dec_v
        return self.inund_head(inund_feat_v, target_hw=target_hw).squeeze(1)

    def forward_inund_only(
        self,
        s1: torch.Tensor,
        tide_state: torch.Tensor,
        frame_valid: Optional[torch.Tensor] = None,
        tide_valid: Optional[torch.Tensor] = None,
        *,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _, h, w = s1.shape
        fv, tv, tide_clean = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)

        valid_idx = fv.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return torch.zeros((b, t, h, w), device=s1.device, dtype=torch.float32)

        batch_idx = valid_idx // t
        s1_v = s1.reshape(b * t, 2, h, w).index_select(0, valid_idx)
        tide_clean_v = tide_clean.reshape(b * t, self.cond_dim).index_select(0, valid_idx)
        tv_v = tv.reshape(b * t).index_select(0, valid_idx)

        backbone_cond = tide_clean_v if (self._s1_has_film and self.use_tide) else None
        dec_v, s2_tide_clean, s2_tv, s2_pres = self._extract_decoded_features(
            s1_v,
            batch_size=b,
            target_hw=(h, w),
            batch_idx=batch_idx,
            backbone_cond=backbone_cond,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        )
        inund_v = self._run_inund_head(
            dec_v,
            tide_clean_v,
            tv_v,
            s2_tide_clean,
            s2_tv,
            s2_pres,
            batch_idx,
            target_hw=(h, w),
        )
        inund_flat = torch.zeros((b * t, h, w), device=s1.device, dtype=torch.float32)
        inund_flat.index_copy_(0, valid_idx, inund_v.float())
        return inund_flat.view(b, t, h, w)

    def forward_inund_pair_fixed_image(
        self,
        s1_1f: torch.Tensor,
        tide_lo: torch.Tensor,
        tide_hi: torch.Tensor,
        *,
        tide_valid_lo: Optional[torch.Tensor] = None,
        tide_valid_hi: Optional[torch.Tensor] = None,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if s1_1f.ndim == 5:
            if s1_1f.shape[1] != 1:
                raise ValueError(
                    f"Expected s1_1f shape (N, 1, 2, H, W) or (N, 2, H, W), got {tuple(s1_1f.shape)}"
                )
            s1_4d = s1_1f[:, 0]
        elif s1_1f.ndim == 4:
            s1_4d = s1_1f
        else:
            raise ValueError(f"Expected 4D/5D s1_1f, got {tuple(s1_1f.shape)}")

        n, _, h, w = s1_4d.shape
        cond_lo = tide_lo[:, 0] if tide_lo.ndim == 3 else tide_lo
        cond_hi = tide_hi[:, 0] if tide_hi.ndim == 3 else tide_hi
        if cond_lo.shape != (n, self.cond_dim) or cond_hi.shape != (n, self.cond_dim):
            raise ValueError(
                f"Expected tide_lo/tide_hi shape ({n}, {self.cond_dim}), "
                f"got {tuple(cond_lo.shape)} and {tuple(cond_hi.shape)}"
            )

        if n == 0:
            empty = torch.zeros((0, h, w), device=s1_4d.device, dtype=torch.float32)
            return empty, empty.clone()

        if tide_valid_lo is None:
            tv_lo = torch.ones((n,), device=s1_4d.device, dtype=torch.bool)
        else:
            tv_lo = (tide_valid_lo[:, 0] if tide_valid_lo.ndim == 2 else tide_valid_lo).to(
                device=s1_4d.device, dtype=torch.bool
            )
            if tv_lo.shape != (n,):
                raise ValueError(f"Expected tide_valid_lo shape ({n},), got {tuple(tide_valid_lo.shape)}")

        if tide_valid_hi is None:
            tv_hi = torch.ones((n,), device=s1_4d.device, dtype=torch.bool)
        else:
            tv_hi = (tide_valid_hi[:, 0] if tide_valid_hi.ndim == 2 else tide_valid_hi).to(
                device=s1_4d.device, dtype=torch.bool
            )
            if tv_hi.shape != (n,):
                raise ValueError(f"Expected tide_valid_hi shape ({n},), got {tuple(tide_valid_hi.shape)}")

        s1_4d = s1_4d.contiguous()
        cond_lo_clean = torch.where(tv_lo.unsqueeze(-1), cond_lo, torch.zeros_like(cond_lo)).contiguous()
        cond_hi_clean = torch.where(tv_hi.unsqueeze(-1), cond_hi, torch.zeros_like(cond_hi)).contiguous()

        if (not self._s1_has_film) or (not self.use_tide):
            batch_idx = torch.arange(n, device=s1_4d.device, dtype=torch.long)
            dec_v, s2_tide_clean, s2_tv, s2_pres = self._extract_decoded_features(
                s1_4d,
                batch_size=n,
                target_hw=(h, w),
                batch_idx=batch_idx,
                backbone_cond=None,
                s2_ref=s2_ref,
                s2_valid=s2_valid,
                s2_tide_state=s2_tide_state,
                s2_tide_valid=s2_tide_valid,
                s2_present=s2_present,
            )
            z_lo = self._run_inund_head(
                dec_v,
                cond_lo_clean,
                tv_lo,
                s2_tide_clean,
                s2_tv,
                s2_pres,
                batch_idx,
                target_hw=(h, w),
            ).float()
            z_hi = self._run_inund_head(
                dec_v,
                cond_hi_clean,
                tv_hi,
                s2_tide_clean,
                s2_tv,
                s2_pres,
                batch_idx,
                target_hw=(h, w),
            ).float()
            return z_lo, z_hi

        s1_5d = s1_4d.unsqueeze(1)
        z_lo = self.forward_inund_only(
            s1_5d,
            cond_lo_clean.unsqueeze(1),
            tide_valid=tv_lo.unsqueeze(1),
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        ).squeeze(1)
        z_hi = self.forward_inund_only(
            s1_5d,
            cond_hi_clean.unsqueeze(1),
            tide_valid=tv_hi.unsqueeze(1),
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        ).squeeze(1)
        return z_lo, z_hi

    def forward(
        self,
        s1: torch.Tensor,
        tide_state: torch.Tensor,
        frame_valid: Optional[torch.Tensor] = None,
        tide_valid: Optional[torch.Tensor] = None,
        *,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t, _, h, w = s1.shape
        fv, tv, tide_clean = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)

        valid_idx = fv.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() == 0:
            return empty_model_outputs(b, t, h, w, s1.device)

        batch_idx = valid_idx // t
        s1_v = s1.reshape(b * t, 2, h, w).index_select(0, valid_idx)
        tide_clean_v = tide_clean.reshape(b * t, self.cond_dim).index_select(0, valid_idx)
        tv_v = tv.reshape(b * t).index_select(0, valid_idx)

        backbone_cond = tide_clean_v if (self._s1_has_film and self.use_tide) else None
        dec_v, s2_tide_clean, s2_tv, s2_pres = self._extract_decoded_features(
            s1_v,
            batch_size=b,
            target_hw=(h, w),
            batch_idx=batch_idx,
            backbone_cond=backbone_cond,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        )

        inund_v = self._run_inund_head(
            dec_v,
            tide_clean_v,
            tv_v,
            s2_tide_clean,
            s2_tv,
            s2_pres,
            batch_idx,
            target_hw=(h, w),
        )
        inund_flat = torch.zeros((b * t, h, w), device=s1.device, dtype=torch.float32)
        inund_flat.index_copy_(0, valid_idx, inund_v.float())
        inund_logits = inund_flat.view(b, t, h, w)

        _, d_dec, hd, wd = dec_v.shape
        dec_flat = torch.zeros((b * t, d_dec, hd, wd), device=s1.device, dtype=dec_v.dtype)
        dec_flat.index_copy_(0, valid_idx, dec_v)
        dec_seq = dec_flat.view(b, t, d_dec, hd, wd)

        f_static, temporal_weights = self.uniform_pool(dec_seq, fv)
        zone_logits = self.zone_head(f_static, target_hw=(h, w)).float()
        hydro_logits = self.hydro_head(f_static, target_hw=(h, w)).float()

        return {
            "inund_logits": inund_logits,
            "zone_logits": zone_logits,
            "hydro_logits": hydro_logits,
            "tide_pred": torch.zeros((b, t), device=s1.device, dtype=torch.float32),
            "temporal_weights": temporal_weights.float(),
        }
