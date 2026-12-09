"""Zero-parameter physical rules, statistical baselines, and matched deep baselines."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from src.data.labels import IGNORE_INDEX
from src.models.tdt_net import (
    FullResGNHead,
    GNDecoderHead,
    GNUnetDecoder,
    MaskedUniformTemporalPool,
    SAROnlyTDTNet,
    UnifiedTDTNet,
    S2ResNet18Encoder,
    build_relative_tide_cond,
    choose_gn_groups,
    empty_model_outputs,
    freeze_module_batchnorm,
    sanitize_frame_and_tide_masks,
    sanitize_s2_ref_inputs,
)
from src.models.tdt_backbone import _load_pretrained_resnet18

DEEP_MODEL_NAMES: Tuple[str, ...] = (
    "sar_tdt_fpn_full",
    "sar_tdt_fpn_no_tide",
    "sar_tdt_fpn_no_gate",
    "sar_tdt_fpn_early_concat",
    "sar_tdt_unet_full",
    "sar_tdt_unet_no_tide",
    "sar_tdt_unet_no_gate",
    "sar_tdt_unet_early_concat",
    "unet_r18_sar",
    "unet_r18_concat",
    "deeplabv3plus_r18_sar",
    "deeplabv3plus_r18_concat",
    "segformer_b0_concat",
)

MULTISOURCE_DEEP_MODEL_NAMES: Tuple[str, ...] = (
    "tdt_ms_unified",
    "tdt_ms_s1_s2_no_tide",
    "tdt_ms_sar_only_tide",
    "tdt_ms_sar_only_no_tide",
    "s2_ref_only_unet",
    "unet_r18_ms_concat",
)

ALL_DEEP_MODEL_NAMES: Tuple[str, ...] = DEEP_MODEL_NAMES + MULTISOURCE_DEEP_MODEL_NAMES

NON_DEEP_BASELINE_NAMES: Tuple[str, ...] = (
    "sar_zero_param",
    "sar_linear_stat",
    "tide_only_stat",
)

def replace_batchnorm_with_groupnorm(module: nn.Module, max_groups: int = 8) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            ch = int(child.num_features)
            gn = nn.GroupNorm(
                num_groups=choose_gn_groups(ch, max_groups=max_groups),
                num_channels=ch,
                eps=float(child.eps),
                affine=bool(child.affine),
            )
            setattr(module, name, gn)
        else:
            replace_batchnorm_with_groupnorm(child, max_groups=max_groups)
    return module

def _load_fair_resnet18_encoder_weights(
    encoder: nn.Module,
    in_channels: int,
    pretrained: bool,
    *,
    use_s2_ref: bool = False,
) -> None:
    if pretrained:
        base = _load_pretrained_resnet18()
        base_sd = base.state_dict()
        filtered = {
            k: v
            for k, v in base_sd.items()
            if k != "conv1.weight" and not k.startswith("fc.")
        }
        encoder.load_state_dict(filtered, strict=False)
        with torch.no_grad():
            rgb_w = base.conv1.weight.data
            rgb_mean = rgb_w.mean(dim=1, keepdim=True)
            if use_s2_ref:
                encoder.conv1.weight[:, :2].copy_(rgb_mean.repeat(1, 2, 1, 1) * 0.25)
                encoder.conv1.weight[:, [4, 3, 2]] = 0.25 * rgb_w
                encoder.conv1.weight[:, [5, 6, 7]] = 0.25 * rgb_mean.repeat(1, 3, 1, 1) / 3.0
                if in_channels > 8:
                    encoder.conv1.weight[:, 8:].zero_()
            else:
                encoder.conv1.weight[:, :2].copy_(rgb_mean.repeat(1, 2, 1, 1) * 0.5)
                if in_channels > 2:
                    encoder.conv1.weight[:, 2:].zero_()
    else:
        with torch.no_grad():
            if use_s2_ref:
                if in_channels > 8:
                    encoder.conv1.weight[:, 8:].zero_()
            elif in_channels > 2:
                encoder.conv1.weight[:, 2:].zero_()

_FullResGNHead = FullResGNHead

class SARZeroParamRule(nn.Module):

    def __init__(
        self,
        s1_mean: Sequence[float],
        s1_std: Sequence[float],
        *,
        vv_thr: float = -16.0,
        vh_thr: float = -22.0,
        scale: float = 2.0,
    ) -> None:
        super().__init__()
        self.supports_zone: bool = False
        self.uses_tide_conditioning: bool = False
        self.supports_s2_ref: bool = False
        self.supports_s2_fallback: bool = False
        self.accepts_raw_s1_inputs: bool = True
        self.baseline_kind: str = "zero_param_physical_rule"
        self.vv_thr = float(vv_thr)
        self.vh_thr = float(vh_thr)
        self.scale = max(float(scale), 1e-6)
        self.register_buffer("s1_mean", torch.as_tensor(s1_mean, dtype=torch.float32).view(2))
        self.register_buffer(
            "s1_std", torch.as_tensor(s1_std, dtype=torch.float32).view(2).clamp(min=1e-6)
        )

    def forward(
        self,
        s1: torch.Tensor,
        tide_state: torch.Tensor,
        frame_valid: Optional[torch.Tensor] = None,
        tide_valid: Optional[torch.Tensor] = None,
        *,
        s1_valid: Optional[torch.Tensor] = None,
        s1_raw_db: Optional[torch.Tensor] = None,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        del s2_ref, s2_valid, s2_tide_state, s2_tide_valid, s2_present
        b, t, _, h, w = s1.shape
        fv, _tv, _ = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)

        if s1_raw_db is not None:
            raw_f = s1_raw_db.to(device=s1.device, dtype=torch.float32)
            vv_db = raw_f[:, :, 0]
            vh_db = raw_f[:, :, 1]
        else:
            mean_v = self.s1_mean.to(device=s1.device, dtype=torch.float32)
            std_v = self.s1_std.to(device=s1.device, dtype=torch.float32)
            vv_db = s1[:, :, 0].float() * std_v[0] + mean_v[0]
            vh_db = s1[:, :, 1].float() * std_v[1] + mean_v[1]

        p_vv = torch.sigmoid((self.vv_thr - vv_db) / self.scale)
        p_vh = torch.sigmoid((self.vh_thr - vh_db) / self.scale)
        p_inund = torch.minimum(p_vv, p_vh).clamp(1e-6, 1.0 - 1e-6)

        fv_4d = fv.view(b, t, 1, 1)
        if s1_valid is not None:
            px_valid = fv_4d & s1_valid.to(device=s1.device, dtype=torch.bool)
        else:
            px_valid = fv_4d.expand(b, t, h, w)
        inund_logits = torch.where(px_valid, torch.logit(p_inund), torch.zeros_like(p_inund))

        px_vf = px_valid.float()
        px_cnt = px_vf.sum(dim=1, keepdim=True)
        has_valid_px = px_cnt > 0.5
        hydro_p = ((p_inund * px_vf).sum(dim=1, keepdim=True) / px_cnt.clamp(min=1.0)).clamp(
            1e-6, 1.0 - 1e-6
        )
        hydro_logits = torch.where(has_valid_px, torch.logit(hydro_p), torch.zeros_like(hydro_p))

        weights = fv.float() / fv.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        return {
            "inund_logits": inund_logits.float(),
            "zone_logits": torch.zeros((b, 5, h, w), device=s1.device, dtype=torch.float32),
            "hydro_logits": hydro_logits.float(),
            "tide_pred": torch.zeros((b, t), device=s1.device, dtype=torch.float32),
            "temporal_weights": weights.float(),
        }

def _subsample_arrays(
    chunks_x: List[np.ndarray],
    chunks_y: List[np.ndarray],
    max_samples: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if not chunks_x:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    x_all = np.concatenate(chunks_x, axis=0)
    y_all = np.concatenate(chunks_y, axis=0)
    if x_all.shape[0] > int(max_samples):
        idx = rng.choice(x_all.shape[0], size=int(max_samples), replace=False)
        x_all = x_all[idx]
        y_all = y_all[idx]
    return x_all, y_all

class SARLinearBaseline(nn.Module):

    def __init__(
        self,
        s1_mean: Sequence[float],
        s1_std: Sequence[float],
        *,
        max_samples: int = 50000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.supports_zone: bool = True
        self.uses_tide_conditioning: bool = False
        self.supports_s2_ref: bool = False
        self.supports_s2_fallback: bool = False
        self.accepts_raw_s1_inputs: bool = True
        self.baseline_kind: str = "statistical_baseline"
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.is_fitted: bool = False

        self.register_buffer("s1_mean", torch.as_tensor(s1_mean, dtype=torch.float32).view(2))
        self.register_buffer(
            "s1_std", torch.as_tensor(s1_std, dtype=torch.float32).view(2).clamp(min=1e-6)
        )
        self.register_buffer("inund_w", torch.zeros((3,), dtype=torch.float32))
        self.register_buffer("inund_b", torch.zeros((), dtype=torch.float32))
        self.register_buffer("zone_w", torch.zeros((5, 3), dtype=torch.float32))
        self.register_buffer("zone_b", torch.full((5,), -20.0, dtype=torch.float32))
        self.register_buffer("hydro_w", torch.zeros((3,), dtype=torch.float32))
        self.register_buffer("hydro_b", torch.full((), 0.5, dtype=torch.float32))

    def _raw_db_feats_np(
        self,
        s1_np: np.ndarray,
        s1_raw_db_np: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if s1_raw_db_np is not None:
            vv = s1_raw_db_np[..., 0, :, :]
            vh = s1_raw_db_np[..., 1, :, :]
        else:
            m = self.s1_mean.detach().cpu().numpy()
            s = self.s1_std.detach().cpu().numpy()
            vv = s1_np[..., 0, :, :] * s[0] + m[0]
            vh = s1_np[..., 1, :, :] * s[1] + m[1]
        return np.stack([vv, vh, vv - vh], axis=-1).astype(np.float32)

    def fit(
        self,
        train_single_loader: Any,
        train_stack_loader: Optional[Any] = None,
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        per_batch_cap = max(256, self.max_samples // max(len(train_single_loader), 1) + 1)

        inund_x_chunks: List[np.ndarray] = []
        inund_y_chunks: List[np.ndarray] = []
        for batch in train_single_loader:
            if not batch:
                continue
            raw_db_np = batch["s1_raw_db"].cpu().numpy() if "s1_raw_db" in batch else None
            feats = self._raw_db_feats_np(batch["s1"].cpu().numpy(), raw_db_np)
            fv = batch["frame_valid"].cpu().numpy().astype(bool)[:, :, None, None]
            s1v = batch["s1_valid"].cpu().numpy().astype(bool)
            iv = batch["inund_valid"].cpu().numpy().astype(bool) & fv & s1v
            if not iv.any():
                continue
            x_b = feats[iv]
            y_b = (batch["inund_target"].cpu().numpy()[iv] >= 0.5).astype(np.int64)
            if x_b.shape[0] > per_batch_cap:
                pick = rng.choice(x_b.shape[0], size=per_batch_cap, replace=False)
                x_b, y_b = x_b[pick], y_b[pick]
            inund_x_chunks.append(x_b)
            inund_y_chunks.append(y_b)

        x_in, y_in = _subsample_arrays(inund_x_chunks, inund_y_chunks, self.max_samples, rng)
        if x_in.shape[0] > 0:
            uniq = np.unique(y_in)
            if uniq.size >= 2:
                clf_in = LogisticRegression(max_iter=300, C=1.0, random_state=self.seed)
                clf_in.fit(x_in, y_in.astype(np.int64))
                self.inund_w.copy_(torch.as_tensor(clf_in.coef_[0], dtype=torch.float32))
                self.inund_b.copy_(torch.as_tensor(float(clf_in.intercept_[0]), dtype=torch.float32))
            else:
                p_const = float(np.clip(np.mean(y_in), 1e-4, 1.0 - 1e-4))
                self.inund_w.zero_()
                self.inund_b.fill_(float(np.log(p_const / (1.0 - p_const))))

        static_loader = train_stack_loader if train_stack_loader is not None else train_single_loader
        st_cap = max(256, self.max_samples // max(len(static_loader), 1) + 1)
        zone_x_chunks: List[np.ndarray] = []
        zone_y_chunks: List[np.ndarray] = []
        hydro_x_chunks: List[np.ndarray] = []
        hydro_y_chunks: List[np.ndarray] = []

        for batch in static_loader:
            if not batch:
                continue
            raw_db_np = batch["s1_raw_db"].cpu().numpy() if "s1_raw_db" in batch else None
            feats = self._raw_db_feats_np(batch["s1"].cpu().numpy(), raw_db_np)
            fv = batch["frame_valid"].cpu().numpy().astype(bool)[:, :, None, None]
            s1v = batch["s1_valid"].cpu().numpy().astype(bool)
            valid_f = (fv & s1v).astype(np.float32)
            cnt = valid_f.sum(axis=1)
            has_s1 = cnt > 0.5
            if not has_s1.any():
                continue
            mean_feats = (feats * valid_f[..., None]).sum(axis=1) / np.maximum(cnt[..., None], 1.0)

            zt = batch["zone_target"].cpu().numpy()
            zv = batch["zone_valid"].cpu().numpy().astype(bool) & has_s1 & (zt != IGNORE_INDEX) & (zt >= 0) & (zt < 5)
            if zv.any():
                xz = mean_feats[zv]
                yz = zt[zv].astype(np.int64)
                if xz.shape[0] > st_cap:
                    pick = rng.choice(xz.shape[0], size=st_cap, replace=False)
                    xz, yz = xz[pick], yz[pick]
                zone_x_chunks.append(xz)
                zone_y_chunks.append(yz)

            hv = batch["hydro_obs_valid"].cpu().numpy().astype(bool) & has_s1
            if hv.any():
                xh = mean_feats[hv]
                yh = batch["hydro_obs_target"].cpu().numpy()[hv].astype(np.float32)
                if xh.shape[0] > st_cap:
                    pick = rng.choice(xh.shape[0], size=st_cap, replace=False)
                    xh, yh = xh[pick], yh[pick]
                hydro_x_chunks.append(xh)
                hydro_y_chunks.append(yh)

        x_z, y_z = _subsample_arrays(zone_x_chunks, zone_y_chunks, self.max_samples, rng)
        self.zone_w.zero_()
        self.zone_b.fill_(-20.0)
        if x_z.shape[0] > 0:
            uniq_z = np.unique(y_z.astype(np.int64))
            if uniq_z.size >= 2:
                clf_z = LogisticRegression(max_iter=300, C=1.0, random_state=self.seed)
                clf_z.fit(x_z, y_z.astype(np.int64))
                if uniq_z.size == 2:
                    c0, c1 = int(clf_z.classes_[0]), int(clf_z.classes_[1])
                    self.zone_w[c0].zero_()
                    self.zone_b[c0] = 0.0
                    self.zone_w[c1].copy_(torch.as_tensor(clf_z.coef_[0], dtype=torch.float32))
                    self.zone_b[c1] = float(clf_z.intercept_[0])
                else:
                    for row_i, cls_id in enumerate(clf_z.classes_.tolist()):
                        cid = int(cls_id)
                        self.zone_w[cid].copy_(torch.as_tensor(clf_z.coef_[row_i], dtype=torch.float32))
                        self.zone_b[cid] = float(clf_z.intercept_[row_i])
            else:
                self.zone_b[int(uniq_z[0])] = 0.0

        x_h, y_h = _subsample_arrays(hydro_x_chunks, hydro_y_chunks, self.max_samples, rng)
        if x_h.shape[0] > 0:
            reg = Ridge(alpha=1.0)
            reg.fit(x_h, y_h)
            self.hydro_w.copy_(torch.as_tensor(reg.coef_, dtype=torch.float32))
            self.hydro_b.copy_(torch.as_tensor(float(reg.intercept_), dtype=torch.float32))

        self.is_fitted = True
        return {
            "n_inund_samples": int(x_in.shape[0]),
            "n_zone_samples": int(x_z.shape[0]),
            "n_hydro_samples": int(x_h.shape[0]),
        }

    def forward(
        self,
        s1: torch.Tensor,
        tide_state: torch.Tensor,
        frame_valid: Optional[torch.Tensor] = None,
        tide_valid: Optional[torch.Tensor] = None,
        *,
        s1_valid: Optional[torch.Tensor] = None,
        s1_raw_db: Optional[torch.Tensor] = None,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        del s2_ref, s2_valid, s2_tide_state, s2_tide_valid, s2_present
        b, t, _, h, w = s1.shape
        fv, _tv, _ = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)
        dev = s1.device

        if s1_raw_db is not None:
            raw_f = s1_raw_db.to(device=dev, dtype=torch.float32)
            vv = raw_f[:, :, 0]
            vh = raw_f[:, :, 1]
        else:
            m = self.s1_mean.to(device=dev, dtype=torch.float32)
            s = self.s1_std.to(device=dev, dtype=torch.float32)
            vv = s1[:, :, 0].float() * s[0] + m[0]
            vh = s1[:, :, 1].float() * s[1] + m[1]
        feats = torch.stack([vv, vh, vv - vh], dim=-1)

        inund_raw = torch.einsum("bthwc,c->bthw", feats, self.inund_w.to(dev)) + self.inund_b.to(dev)
        fv_4d = fv.view(b, t, 1, 1)
        if s1_valid is not None:
            px_valid = fv_4d & s1_valid.to(device=dev, dtype=torch.bool)
        else:
            px_valid = fv_4d.expand(b, t, h, w)
        inund_logits = torch.where(px_valid, inund_raw, torch.zeros_like(inund_raw))

        px_vf = px_valid.float()
        px_cnt = px_vf.sum(dim=1)
        has_valid_px = px_cnt > 0.5
        denom = px_cnt.clamp(min=1.0).unsqueeze(-1)
        mean_feats = (feats * px_vf.unsqueeze(-1)).sum(dim=1) / denom

        zone_raw = (
            torch.einsum("bhwc,kc->bkhw", mean_feats, self.zone_w.to(dev))
            + self.zone_b.to(dev).view(1, 5, 1, 1)
        )
        zone_logits = torch.where(has_valid_px.unsqueeze(1), zone_raw, torch.zeros_like(zone_raw))
        hydro_raw = (
            torch.einsum("bhwc,c->bhw", mean_feats, self.hydro_w.to(dev)) + self.hydro_b.to(dev)
        ).unsqueeze(1)
        hydro_p = hydro_raw.clamp(1e-5, 1.0 - 1e-5)
        hydro_logits = torch.where(
            has_valid_px.unsqueeze(1), torch.logit(hydro_p), torch.zeros_like(hydro_p)
        )

        weights = fv.float() / fv.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        return {
            "inund_logits": inund_logits.float(),
            "zone_logits": zone_logits.float(),
            "hydro_logits": hydro_logits.float(),
            "tide_pred": torch.zeros((b, t), device=dev, dtype=torch.float32),
            "temporal_weights": weights.float(),
        }

class TideOnlyLogisticBaseline(nn.Module):

    def __init__(self, *, cond_dim: int = 5, seed: int = 42) -> None:
        super().__init__()
        self.supports_zone: bool = False
        self.uses_tide_conditioning: bool = True
        self.supports_s2_ref: bool = False
        self.supports_s2_fallback: bool = False
        self.baseline_kind: str = "statistical_baseline"
        self.cond_dim = int(cond_dim)
        self.seed = int(seed)
        self.is_fitted: bool = False
        self.register_buffer("inund_w", torch.zeros((self.cond_dim,), dtype=torch.float32))
        self.register_buffer("inund_b", torch.zeros((), dtype=torch.float32))

    def fit(self, train_single_loader: Any) -> Dict[str, Any]:
        rows_x: List[np.ndarray] = []
        rows_y: List[int] = []
        rows_w: List[float] = []

        for batch in train_single_loader:
            if not batch:
                continue
            ts = batch["tide_state"].cpu().numpy()
            fv = batch["frame_valid"].cpu().numpy().astype(bool)
            tv = batch["tide_valid"].cpu().numpy().astype(bool) & fv
            iv = batch["inund_valid"].cpu().numpy().astype(bool)
            yt = batch["inund_target"].cpu().numpy() >= 0.5

            b, t = fv.shape
            for bi in range(b):
                for ti in range(t):
                    if not bool(tv[bi, ti]):
                        continue
                    m = iv[bi, ti]
                    if not m.any():
                        continue
                    n_pos = int(np.sum(m & yt[bi, ti]))
                    n_neg = int(np.sum(m & (~yt[bi, ti])))
                    if n_pos > 0:
                        rows_x.append(ts[bi, ti].astype(np.float64))
                        rows_y.append(1)
                        rows_w.append(float(n_pos))
                    if n_neg > 0:
                        rows_x.append(ts[bi, ti].astype(np.float64))
                        rows_y.append(0)
                        rows_w.append(float(n_neg))

        if rows_x:
            x_arr = np.asarray(rows_x, dtype=np.float64)
            y_arr = np.asarray(rows_y, dtype=np.int64)
            w_arr = np.asarray(rows_w, dtype=np.float64)
            w_norm = w_arr * (float(w_arr.size) / max(float(w_arr.sum()), 1.0))
            if np.unique(y_arr).size >= 2:
                clf = LogisticRegression(max_iter=300, C=1.0, random_state=self.seed)
                clf.fit(x_arr, y_arr, sample_weight=w_norm)
                self.inund_w.copy_(torch.as_tensor(clf.coef_[0], dtype=torch.float32))
                self.inund_b.copy_(torch.as_tensor(float(clf.intercept_[0]), dtype=torch.float32))
            else:
                p_const = float(np.clip(np.mean(y_arr), 1e-4, 1.0 - 1e-4))
                self.inund_w.zero_()
                self.inund_b.fill_(float(np.log(p_const / (1.0 - p_const))))

        self.is_fitted = True
        return {"n_weighted_rows": int(len(rows_x))}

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
        dev = s1.device

        logits_bt = (tide_clean.float() * self.inund_w.to(dev)).sum(dim=-1) + self.inund_b.to(dev)
        logits_bt = torch.where(fv, logits_bt, torch.zeros_like(logits_bt))
        inund_logits = logits_bt.view(b, t, 1, 1).expand(b, t, h, w).contiguous()

        probs_bt = torch.sigmoid(logits_bt) * fv.float()
        hydro_p = (probs_bt.sum(dim=1) / fv.float().sum(dim=1).clamp(min=1.0)).clamp(1e-6, 1.0 - 1e-6)
        hydro_bt = torch.where(fv.any(dim=1), torch.logit(hydro_p), torch.zeros_like(hydro_p))
        hydro_logits = hydro_bt.view(b, 1, 1, 1).expand(b, 1, h, w).contiguous()

        weights = fv.float() / fv.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        return {
            "inund_logits": inund_logits.float(),
            "zone_logits": torch.zeros((b, 5, h, w), device=dev, dtype=torch.float32),
            "hydro_logits": hydro_logits.float(),
            "tide_pred": torch.zeros((b, t), device=dev, dtype=torch.float32),
            "temporal_weights": weights.float(),
        }

class S2RefOnlyUNetBaseline(nn.Module):

    is_static_only: bool = True

    def __init__(
        self,
        *,
        pretrained: bool = True,
        freeze_backbone_bn: bool = True,
        cond_dim: int = 5,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.freeze_backbone_bn = bool(freeze_backbone_bn)
        self.supports_zone: bool = True
        self.uses_tide_conditioning: bool = False
        self.supports_s2_ref: bool = True
        self.supports_s2_fallback: bool = False

        self.s2_backbone = S2ResNet18Encoder(
            pretrained=bool(pretrained),
            freeze_backbone_bn=self.freeze_backbone_bn,
        )
        dec_channels = 16
        self.unet_decoder = GNUnetDecoder(
            encoder_channels=(64, 64, 128, 256, 512),
            decoder_channels=(256, 128, 64, 32, dec_channels),
        )
        self.inund_head = FullResGNHead(dec_channels, 1, hidden_channels=32)
        self.zone_head = FullResGNHead(dec_channels, 5, hidden_channels=32)
        self.hydro_head = FullResGNHead(dec_channels, 1, hidden_channels=32)

        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.s2_backbone)

    def train(self, mode: bool = True) -> "S2RefOnlyUNetBaseline":
        super().train(mode)
        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.s2_backbone)
        return self

    def _decode_present_s2(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        s2_clean, s2_valid_f, _s2_t, _s2_tv, pres = sanitize_s2_ref_inputs(
            batch_size,
            height,
            width,
            device,
            dtype,
            cond_dim=self.cond_dim,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        )
        pres_idx = pres.nonzero(as_tuple=False).squeeze(-1)
        if s2_clean is None or pres_idx.numel() == 0:
            return None, pres_idx

        s2_in = torch.cat([s2_clean, s2_valid_f], dim=1).index_select(0, pres_idx).contiguous().float()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            s2_feats = self.s2_backbone(s2_in)
            dec_p = self.unet_decoder(s2_feats, target_hw=(height, width))
        return dec_p, pres_idx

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
        fv, _tv, _ = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)
        if not bool(fv.any().item()):
            return torch.zeros((b, t, h, w), device=s1.device, dtype=torch.float32)

        dec_p, pres_idx = self._decode_present_s2(
            b,
            h,
            w,
            s1.device,
            s1.dtype,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        )
        if dec_p is None:
            return torch.zeros((b, t, h, w), device=s1.device, dtype=torch.float32)

        with torch.amp.autocast(device_type=s1.device.type, enabled=False):
            inund_p = self.inund_head(dec_p.float(), target_hw=(h, w)).squeeze(1).float()
        inund_b = torch.zeros((b, h, w), device=s1.device, dtype=torch.float32)
        inund_b.index_copy_(0, pres_idx, inund_p)

        inund_bt = inund_b.unsqueeze(1).expand(b, t, h, w)
        return torch.where(fv.view(b, t, 1, 1), inund_bt, torch.zeros_like(inund_bt))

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
        del tide_valid_lo, tide_valid_hi
        if s1_1f.ndim == 5:
            if s1_1f.shape[1] != 1:
                raise ValueError(
                    f"Expected s1_1f shape (N, 1, 2, H, W) or (N, 2, H, W), got {tuple(s1_1f.shape)}"
                )
            s1_5d = s1_1f
        elif s1_1f.ndim == 4:
            s1_5d = s1_1f.unsqueeze(1)
        else:
            raise ValueError(f"Expected 4D/5D s1_1f, got {tuple(s1_1f.shape)}")

        n, _, _, h, w = s1_5d.shape
        cond_lo = tide_lo.unsqueeze(1) if tide_lo.ndim == 2 else tide_lo
        cond_hi = tide_hi.unsqueeze(1) if tide_hi.ndim == 2 else tide_hi
        if cond_lo.shape != (n, 1, self.cond_dim) or cond_hi.shape != (n, 1, self.cond_dim):
            raise ValueError(
                f"Expected tide_lo/tide_hi shape ({n}, {self.cond_dim}), "
                f"got {tuple(cond_lo.shape)} and {tuple(cond_hi.shape)}"
            )
        if n == 0:
            empty = torch.zeros((0, h, w), device=s1_5d.device, dtype=torch.float32)
            return empty, empty.clone()

        z = self.forward_inund_only(
            s1_5d,
            cond_lo,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        ).squeeze(1)
        return z, z.clone()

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
        fv, _tv, _ = sanitize_frame_and_tide_masks(s1, tide_state, frame_valid, tide_valid)
        if not bool(fv.any().item()):
            return empty_model_outputs(b, t, h, w, s1.device)

        dec_p, pres_idx = self._decode_present_s2(
            b,
            h,
            w,
            s1.device,
            s1.dtype,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        )
        fv_f = fv.float()
        weights = (fv_f / fv_f.sum(dim=1, keepdim=True).clamp(min=1.0)).float()

        if dec_p is None:
            out = empty_model_outputs(b, t, h, w, s1.device)
            out["temporal_weights"] = weights
            return out

        with torch.amp.autocast(device_type=s1.device.type, enabled=False):
            dec_p_f32 = dec_p.float()
            inund_p = self.inund_head(dec_p_f32, target_hw=(h, w)).squeeze(1).float()
            zone_p = self.zone_head(dec_p_f32, target_hw=(h, w)).float()
            hydro_p = self.hydro_head(dec_p_f32, target_hw=(h, w)).float()

        inund_b = torch.zeros((b, h, w), device=s1.device, dtype=torch.float32)
        zone_logits = torch.zeros((b, 5, h, w), device=s1.device, dtype=torch.float32)
        hydro_logits = torch.zeros((b, 1, h, w), device=s1.device, dtype=torch.float32)
        inund_b.index_copy_(0, pres_idx, inund_p)
        zone_logits.index_copy_(0, pres_idx, zone_p)
        hydro_logits.index_copy_(0, pres_idx, hydro_p)

        inund_bt = inund_b.unsqueeze(1).expand(b, t, h, w)
        inund_logits = torch.where(fv.view(b, t, 1, 1), inund_bt, torch.zeros_like(inund_bt))

        return {
            "inund_logits": inund_logits,
            "zone_logits": zone_logits,
            "hydro_logits": hydro_logits,
            "tide_pred": torch.zeros((b, t), device=s1.device, dtype=torch.float32),
            "temporal_weights": weights,
        }

class SMPBaseline(nn.Module):

    def __init__(
        self,
        arch: str = "unet",
        *,
        use_tide_concat: bool = False,
        use_s2_ref: bool = False,
        cond_dim: int = 5,
        pretrained: bool = True,
        freeze_backbone_bn: bool = True,
    ) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        arch_l = str(arch).lower()
        if arch_l not in ("unet", "deeplabv3plus"):
            raise ValueError(f"Unsupported arch={arch!r}; expected 'unet' or 'deeplabv3plus'")

        self.arch = arch_l
        self.use_tide_concat = bool(use_tide_concat)
        self.use_s2_ref = bool(use_s2_ref)
        self.cond_dim = int(cond_dim)
        if self.use_s2_ref:
            self.in_channels = (2 + 6 + 1 + self.cond_dim + 2) if self.use_tide_concat else (2 + 6 + 1 + 1)
        else:
            self.in_channels = 2 + self.cond_dim if self.use_tide_concat else 2
        self.freeze_backbone_bn = bool(freeze_backbone_bn)
        self.supports_zone: bool = True
        self.uses_tide_conditioning: bool = bool(self.use_tide_concat)
        self.supports_s2_ref: bool = bool(self.use_s2_ref)
        self.supports_s2_fallback: bool = bool(self.use_s2_ref)

        if self.arch == "unet":
            base = smp.Unet(
                encoder_name="resnet18",
                encoder_weights=None,
                in_channels=self.in_channels,
                classes=1,
            )
            dec_channels = 16
        else:
            base = smp.DeepLabV3Plus(
                encoder_name="resnet18",
                encoder_weights=None,
                in_channels=self.in_channels,
                classes=1,
            )
            dec_channels = 256

        self.encoder = base.encoder
        self.decoder = replace_batchnorm_with_groupnorm(base.decoder)
        _load_fair_resnet18_encoder_weights(
            self.encoder,
            self.in_channels,
            pretrained=bool(pretrained),
            use_s2_ref=self.use_s2_ref,
        )

        self.uniform_pool = MaskedUniformTemporalPool()
        if self.arch == "unet":
            self.inund_head: nn.Module = _FullResGNHead(dec_channels, 1)
            self.zone_head: nn.Module = _FullResGNHead(dec_channels, 5)
            self.hydro_head: nn.Module = _FullResGNHead(dec_channels, 1)
        else:
            self.inund_head = GNDecoderHead(in_channels=dec_channels, fine_channels=0, out_channels=1)
            self.zone_head = GNDecoderHead(in_channels=dec_channels, fine_channels=0, out_channels=5)
            self.hydro_head = GNDecoderHead(in_channels=dec_channels, fine_channels=0, out_channels=1)

        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.encoder)

    def train(self, mode: bool = True) -> "SMPBaseline":
        super().train(mode)
        if self.freeze_backbone_bn:
            freeze_module_batchnorm(self.encoder)
        return self

    def _run_head(self, head: nn.Module, feat: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        if isinstance(head, GNDecoderHead):
            return head(feat, None, target_hw)
        return head(feat, target_hw)

    def _encode_decode_valid(
        self,
        s1: torch.Tensor,
        tide_clean: torch.Tensor,
        tv: torch.Tensor,
        valid_idx: torch.Tensor,
        *,
        s2_ref: Optional[torch.Tensor] = None,
        s2_valid: Optional[torch.Tensor] = None,
        s2_tide_state: Optional[torch.Tensor] = None,
        s2_tide_valid: Optional[torch.Tensor] = None,
        s2_present: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _, h, w = s1.shape
        s1_v = s1.reshape(b * t, 2, h, w).index_select(0, valid_idx)
        n_v = int(s1_v.shape[0])

        if self.use_s2_ref:
            batch_idx = valid_idx // t
            s2_clean, s2_valid_f, s2_tide_clean, s2_tv, s2_pres = sanitize_s2_ref_inputs(
                b,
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
            if s2_clean is not None and bool(s2_pres.any().item()):
                s2_ref_b = s2_clean.index_select(0, batch_idx)
                s2_valid_b = s2_valid_f.index_select(0, batch_idx)
            else:
                s2_ref_b = torch.zeros((n_v, 6, h, w), device=s1_v.device, dtype=s1_v.dtype)
                s2_valid_b = torch.zeros((n_v, 1, h, w), device=s1_v.device, dtype=s1_v.dtype)

            if self.use_tide_concat:
                tide_clean_v = tide_clean.reshape(b * t, self.cond_dim).index_select(0, valid_idx)
                tv_v = tv.reshape(b * t).index_select(0, valid_idx)
                cond_7d = build_relative_tide_cond(
                    tide_clean_v,
                    tv_v,
                    s2_tide_clean,
                    s2_tv,
                    s2_pres,
                    batch_idx,
                )
                cond_map = cond_7d.to(dtype=s1_v.dtype).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
                x_v = torch.cat([s1_v, s2_ref_b, s2_valid_b, cond_map], dim=1)
            else:
                pres_map = (
                    s2_pres.index_select(0, batch_idx)
                    .to(dtype=s1_v.dtype)
                    .view(n_v, 1, 1, 1)
                    .expand(n_v, 1, h, w)
                )
                x_v = torch.cat([s1_v, s2_ref_b, s2_valid_b, pres_map], dim=1)
        elif self.use_tide_concat:
            cond_v = tide_clean.reshape(b * t, self.cond_dim).index_select(0, valid_idx)
            cond_map = cond_v.to(dtype=s1_v.dtype).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
            x_v = torch.cat([s1_v, cond_map], dim=1)
        else:
            x_v = s1_v
        enc_feats = self.encoder(x_v)
        return self.decoder(enc_feats)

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

        dec_v = self._encode_decode_valid(
            s1,
            tide_clean,
            tv,
            valid_idx,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        )
        inund_v = self._run_head(self.inund_head, dec_v, (h, w)).squeeze(1)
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
        if tide_valid_hi is None:
            tv_hi = torch.ones((n,), device=s1_4d.device, dtype=torch.bool)
        else:
            tv_hi = (tide_valid_hi[:, 0] if tide_valid_hi.ndim == 2 else tide_valid_hi).to(
                device=s1_4d.device, dtype=torch.bool
            )

        s1_5d = s1_4d.contiguous().unsqueeze(1)
        if not self.use_tide_concat:
            z = self.forward_inund_only(
                s1_5d,
                cond_lo.contiguous().unsqueeze(1),
                tide_valid=tv_lo.unsqueeze(1),
                s2_ref=s2_ref,
                s2_valid=s2_valid,
                s2_tide_state=s2_tide_state,
                s2_tide_valid=s2_tide_valid,
                s2_present=s2_present,
            ).squeeze(1)
            return z, z.clone()

        z_lo = self.forward_inund_only(
            s1_5d,
            cond_lo.contiguous().unsqueeze(1),
            tide_valid=tv_lo.unsqueeze(1),
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        ).squeeze(1)
        z_hi = self.forward_inund_only(
            s1_5d,
            cond_hi.contiguous().unsqueeze(1),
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

        dec_v = self._encode_decode_valid(
            s1,
            tide_clean,
            tv,
            valid_idx,
            s2_ref=s2_ref,
            s2_valid=s2_valid,
            s2_tide_state=s2_tide_state,
            s2_tide_valid=s2_tide_valid,
            s2_present=s2_present,
        )

        inund_v = self._run_head(self.inund_head, dec_v, (h, w)).squeeze(1)
        inund_flat = torch.zeros((b * t, h, w), device=s1.device, dtype=torch.float32)
        inund_flat.index_copy_(0, valid_idx, inund_v.float())
        inund_logits = inund_flat.view(b, t, h, w)

        _, c_d, h_d, w_d = dec_v.shape
        dec_flat = torch.zeros((b * t, c_d, h_d, w_d), device=s1.device, dtype=dec_v.dtype)
        dec_flat.index_copy_(0, valid_idx, dec_v)
        dec_seq = dec_flat.view(b, t, c_d, h_d, w_d)

        f_static, temporal_weights = self.uniform_pool(dec_seq, fv)
        zone_logits = self._run_head(self.zone_head, f_static, (h, w)).float()
        hydro_logits = self._run_head(self.hydro_head, f_static, (h, w)).float()

        return {
            "inund_logits": inund_logits,
            "zone_logits": zone_logits,
            "hydro_logits": hydro_logits,
            "tide_pred": torch.zeros((b, t), device=s1.device, dtype=torch.float32),
            "temporal_weights": temporal_weights.float(),
        }

class SegFormerBaseline(nn.Module):

    def __init__(
        self,
        *,
        use_tide_concat: bool = True,
        cond_dim: int = 5,
        pretrained: bool = False,
        freeze_backbone_bn: bool = True,
    ) -> None:
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        del pretrained, freeze_backbone_bn
        self.use_tide_concat = bool(use_tide_concat)
        self.cond_dim = int(cond_dim)
        self.in_channels = 2 + self.cond_dim if self.use_tide_concat else 2
        self.supports_zone: bool = True
        self.uses_tide_conditioning: bool = bool(self.use_tide_concat)
        self.supports_s2_ref: bool = False
        self.supports_s2_fallback: bool = False
        self.is_from_scratch_reference: bool = True
        self.init_regime: str = "from_scratch_mit_b0"

        dec_dim = 256
        cfg = SegformerConfig(
            num_labels=1,
            num_channels=self.in_channels,
            depths=[2, 2, 2, 2],
            hidden_sizes=[32, 64, 160, 256],
            sr_ratios=[8, 4, 2, 1],
            num_attention_heads=[1, 2, 5, 8],
            decoder_hidden_size=dec_dim,
            semantic_loss_ignore_index=-100,
        )
        base = SegformerForSemanticSegmentation(cfg)
        self.segformer = base.segformer
        self.decode_head = replace_batchnorm_with_groupnorm(base.decode_head)
        self.decode_head.classifier = nn.Identity()

        if self.in_channels > 2:
            for mod in self.segformer.modules():
                if isinstance(mod, nn.Conv2d) and mod.in_channels == self.in_channels:
                    with torch.no_grad():
                        mod.weight[:, 2:].zero_()
                    break

        self.uniform_pool = MaskedUniformTemporalPool()
        self.inund_head = GNDecoderHead(in_channels=dec_dim, fine_channels=0, out_channels=1)
        self.zone_head = GNDecoderHead(in_channels=dec_dim, fine_channels=0, out_channels=5)
        self.hydro_head = GNDecoderHead(in_channels=dec_dim, fine_channels=0, out_channels=1)

    def _encode_decode_valid(
        self,
        s1: torch.Tensor,
        tide_clean: torch.Tensor,
        valid_idx: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _, h, w = s1.shape
        s1_v = s1.reshape(b * t, 2, h, w).index_select(0, valid_idx)
        if self.use_tide_concat:
            cond_v = tide_clean.reshape(b * t, self.cond_dim).index_select(0, valid_idx)
            cond_map = cond_v.to(dtype=s1_v.dtype).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
            x_v = torch.cat([s1_v, cond_map], dim=1)
        else:
            x_v = s1_v
        enc_out = self.segformer(pixel_values=x_v, output_hidden_states=True, return_dict=True)
        return self.decode_head(enc_out.hidden_states)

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

        dec_v = self._encode_decode_valid(s1, tide_clean, valid_idx)
        inund_v = self.inund_head(dec_v, None, (h, w)).squeeze(1)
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

        tv_lo = (
            torch.ones((n,), device=s1_4d.device, dtype=torch.bool)
            if tide_valid_lo is None
            else (tide_valid_lo[:, 0] if tide_valid_lo.ndim == 2 else tide_valid_lo).to(
                device=s1_4d.device, dtype=torch.bool
            )
        )
        tv_hi = (
            torch.ones((n,), device=s1_4d.device, dtype=torch.bool)
            if tide_valid_hi is None
            else (tide_valid_hi[:, 0] if tide_valid_hi.ndim == 2 else tide_valid_hi).to(
                device=s1_4d.device, dtype=torch.bool
            )
        )
        s1_pair = torch.cat([s1_4d, s1_4d], dim=0).unsqueeze(1)
        tide_pair = torch.cat([cond_lo, cond_hi], dim=0).unsqueeze(1)
        tv_pair = torch.cat([tv_lo, tv_hi], dim=0).unsqueeze(1)
        z_pair = self.forward_inund_only(s1_pair, tide_pair, tide_valid=tv_pair).squeeze(1)
        return z_pair[:n], z_pair[n:]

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

        dec_v = self._encode_decode_valid(s1, tide_clean, valid_idx)

        inund_v = self.inund_head(dec_v, None, (h, w)).squeeze(1)
        inund_flat = torch.zeros((b * t, h, w), device=s1.device, dtype=torch.float32)
        inund_flat.index_copy_(0, valid_idx, inund_v.float())
        inund_logits = inund_flat.view(b, t, h, w)

        _, c_d, h_d, w_d = dec_v.shape
        dec_flat = torch.zeros((b * t, c_d, h_d, w_d), device=s1.device, dtype=dec_v.dtype)
        dec_flat.index_copy_(0, valid_idx, dec_v)
        dec_seq = dec_flat.view(b, t, c_d, h_d, w_d)

        f_static, temporal_weights = self.uniform_pool(dec_seq, fv)
        zone_logits = self.zone_head(f_static, None, (h, w)).float()
        hydro_logits = self.hydro_head(f_static, None, (h, w)).float()

        return {
            "inund_logits": inund_logits,
            "zone_logits": zone_logits,
            "hydro_logits": hydro_logits,
            "tide_pred": torch.zeros((b, t), device=s1.device, dtype=torch.float32),
            "temporal_weights": temporal_weights.float(),
        }

def build_model(
    model_name: str,
    *,
    pretrained: bool = True,
    freeze_backbone_bn: bool = True,
    **kwargs: Any,
) -> nn.Module:
    name = str(model_name).strip().lower()
    if name == "sar_tdt_fpn_full":
        return SAROnlyTDTNet(
            variant="full",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "sar_tdt_fpn_no_tide":
        return SAROnlyTDTNet(
            variant="no_tide",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "sar_tdt_fpn_no_gate":
        return SAROnlyTDTNet(
            variant="no_gate",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "sar_tdt_fpn_early_concat":
        return SAROnlyTDTNet(
            variant="early_concat",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "sar_tdt_unet_full":
        return SAROnlyTDTNet(
            variant="full",
            decoder_type="unet_gn",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "sar_tdt_unet_no_tide":
        return SAROnlyTDTNet(
            variant="no_tide",
            decoder_type="unet_gn",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "sar_tdt_unet_no_gate":
        return SAROnlyTDTNet(
            variant="no_gate",
            decoder_type="unet_gn",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "sar_tdt_unet_early_concat":
        return SAROnlyTDTNet(
            variant="early_concat",
            decoder_type="unet_gn",
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "unet_r18_sar":
        return SMPBaseline(
            arch="unet",
            use_tide_concat=False,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "unet_r18_concat":
        return SMPBaseline(
            arch="unet",
            use_tide_concat=True,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "deeplabv3plus_r18_sar":
        return SMPBaseline(
            arch="deeplabv3plus",
            use_tide_concat=False,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "deeplabv3plus_r18_concat":
        return SMPBaseline(
            arch="deeplabv3plus",
            use_tide_concat=True,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "segformer_b0_concat":
        return SegFormerBaseline(
            use_tide_concat=True,
            pretrained=False,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "tdt_ms_unified":
        return UnifiedTDTNet(
            use_s2=True,
            use_tide=True,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "tdt_ms_s1_s2_no_tide":
        return UnifiedTDTNet(
            use_s2=True,
            use_tide=False,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "tdt_ms_sar_only_tide":
        return UnifiedTDTNet(
            use_s2=False,
            use_tide=True,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "tdt_ms_sar_only_no_tide":
        return UnifiedTDTNet(
            use_s2=False,
            use_tide=False,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "s2_ref_only_unet":
        return S2RefOnlyUNetBaseline(
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    if name == "unet_r18_ms_concat":
        return SMPBaseline(
            arch="unet",
            use_tide_concat=True,
            use_s2_ref=True,
            pretrained=pretrained,
            freeze_backbone_bn=freeze_backbone_bn,
            **kwargs,
        )
    raise ValueError(
        f"Unsupported deep model_name={model_name!r}; expected one of {ALL_DEEP_MODEL_NAMES}"
    )
