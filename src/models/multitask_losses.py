"""Multi-task FP32 losses with real-pair and counterfactual tidal monotonicity."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.labels import IGNORE_INDEX, is_same_phase_or_both_slack

def compute_counterfactual_mono_loss(
    z_lo: torch.Tensor,
    z_hi: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    zl_f = z_lo.float()
    zh_f = z_hi.float()
    m = mask.to(device=zl_f.device, dtype=torch.bool)
    if m.shape != zl_f.shape or m.shape != zh_f.shape:
        raise ValueError(
            "Shape mismatch in compute_counterfactual_mono_loss: "
            f"z_lo={tuple(zl_f.shape)}, z_hi={tuple(zh_f.shape)}, mask={tuple(m.shape)}"
        )
    n_px = int(m.sum().item())
    if n_px == 0:
        zero = zl_f.reshape(-1)[:0].sum() + zh_f.reshape(-1)[:0].sum()
        return zero, 0

    z_lo_v = zl_f[m]
    z_hi_v = zh_f[m]
    loss_cf = F.relu(z_lo_v - z_hi_v).mean()
    return loss_cf, n_px

class MultiTaskTidalLoss(nn.Module):

    def __init__(
        self,
        *,
        lambda_inund: float = 1.0,
        lambda_zone: float = 1.0,
        lambda_hydro: float = 1.0,
        lambda_tide_aux: float = 0.0,
        lambda_mono: float = 0.0,
        lambda_mono_cf: float = 0.0,
        mono_min_delta_h_m: float = 0.30,
        mono_real_eps: float = 0.01,
        mono_cross_phase_weight: float = 0.0,
        slack_dh_dt_mh: float = 0.08,
        zone_class_weights: Optional[torch.Tensor] = None,
        inund_bce_weight: float = 0.5,
        inund_dice_weight: float = 0.5,
        zone_ce_weight: float = 0.5,
        zone_dice_weight: float = 0.5,
        hydro_smooth_l1_beta: float = 0.1,
        hydro_intertidal_weight: float = 1.0,
        tide_aux_beta: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if (not math.isfinite(float(hydro_intertidal_weight))) or float(hydro_intertidal_weight) <= 0.0:
            raise ValueError(
                f"Expected positive finite hydro_intertidal_weight, got {hydro_intertidal_weight!r}"
            )
        self.lambda_inund = float(lambda_inund)
        self.lambda_zone = float(lambda_zone)
        self.lambda_hydro = float(lambda_hydro)
        self.lambda_tide_aux = float(lambda_tide_aux)
        self.lambda_mono = float(lambda_mono)
        self.lambda_mono_cf = float(lambda_mono_cf)
        self.mono_min_delta_h_m = float(mono_min_delta_h_m)
        self.mono_real_eps = float(mono_real_eps)
        self.mono_cross_phase_weight = float(mono_cross_phase_weight)
        self.slack_dh_dt_mh = float(slack_dh_dt_mh)
        self.inund_bce_weight = float(inund_bce_weight)
        self.inund_dice_weight = float(inund_dice_weight)
        self.zone_ce_weight = float(zone_ce_weight)
        self.zone_dice_weight = float(zone_dice_weight)
        self.hydro_smooth_l1_beta = float(hydro_smooth_l1_beta)
        self.hydro_intertidal_weight = float(hydro_intertidal_weight)
        self.tide_aux_beta = float(tide_aux_beta)
        self.eps = float(eps)

        if zone_class_weights is not None:
            cw = torch.as_tensor(zone_class_weights, dtype=torch.float32)
            if cw.shape != (5,):
                raise ValueError(f"Expected zone_class_weights shape (5,), got {tuple(cw.shape)}")
            self.register_buffer("zone_class_weights", cw)
        else:
            self.register_buffer("zone_class_weights", None)

    def _compute_inund_loss(
        self,
        inund_logits: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, int]:
        logits_f = inund_logits.float()
        zero = logits_f.reshape(-1)[:0].sum()

        inund_valid = batch["inund_valid"].to(device=logits_f.device, dtype=torch.bool)
        if "frame_valid" in batch:
            fv = batch["frame_valid"].to(device=logits_f.device, dtype=torch.bool)
            inund_valid = inund_valid & fv.unsqueeze(-1).unsqueeze(-1)
        else:
            fv = torch.ones(logits_f.shape[:2], device=logits_f.device, dtype=torch.bool)

        n_valid_frames = int(fv.sum().item())
        if n_valid_frames == 0:
            return zero, 0

        inund_target = batch["inund_target"].to(device=logits_f.device, dtype=torch.float32)
        if "inund_weight" in batch:
            w_match = batch["inund_weight"].to(device=logits_f.device, dtype=torch.float32)
        else:
            w_match = torch.ones(logits_f.shape[:2], device=logits_f.device, dtype=torch.float32)

        if "inund_donor_inv_freq" in batch:
            w_inv_freq = batch["inund_donor_inv_freq"].to(device=logits_f.device, dtype=torch.float32)
        else:
            w_inv_freq = torch.ones(logits_f.shape[:2], device=logits_f.device, dtype=torch.float32)

        frame_scale = (w_match * w_inv_freq).clamp(min=0.0)
        b_sz, t_sz = logits_f.shape[:2]

        weighted_sum = zero
        n_valid_px = 0
        for bi in range(b_sz):
            for ti in range(t_sz):
                if not bool(fv[bi, ti].item()):
                    continue
                sc = float(frame_scale[bi, ti].detach().item())
                if sc <= 0.0:
                    continue
                m_bt = inund_valid[bi, ti]
                cnt_bt = int(m_bt.sum().item())
                if cnt_bt == 0:
                    continue
                n_valid_px += cnt_bt
                l_v = logits_f[bi, ti][m_bt]
                y_v = inund_target[bi, ti][m_bt]
                bce_bt = F.binary_cross_entropy_with_logits(l_v, y_v, reduction="mean")
                p_v = torch.sigmoid(l_v)
                inter_bt = (p_v * y_v).sum()
                denom_bt = p_v.sum() + y_v.sum()
                dice_bt = 1.0 - (2.0 * inter_bt + self.eps) / (denom_bt + self.eps)
                frame_loss = self.inund_bce_weight * bce_bt + self.inund_dice_weight * dice_bt
                weighted_sum = weighted_sum + frame_scale[bi, ti] * frame_loss

        if n_valid_px == 0:
            return zero, 0

        loss = weighted_sum / float(n_valid_frames)
        return loss, n_valid_px

    def _compute_zone_loss(
        self,
        zone_logits: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, int]:
        logits_f = zone_logits.float()
        zero = logits_f.reshape(-1)[:0].sum()

        zone_target = batch["zone_target"].to(device=logits_f.device, dtype=torch.long)
        zone_valid = batch["zone_valid"].to(device=logits_f.device, dtype=torch.bool)
        valid_px = zone_valid & (zone_target != IGNORE_INDEX)
        n_valid_px = int(valid_px.sum().item())
        if n_valid_px == 0:
            return zero, 0

        logits_valid = logits_f.permute(0, 2, 3, 1)[valid_px]
        tgt_valid = zone_target[valid_px]
        cw = self.zone_class_weights.float() if self.zone_class_weights is not None else None
        loss_ce = F.cross_entropy(
            logits_valid,
            tgt_valid,
            weight=cw,
            reduction="mean",
        )

        probs_valid = torch.softmax(logits_valid, dim=1)
        present_dices: List[torch.Tensor] = []
        for cls_id in range(5):
            gt_c = tgt_valid == cls_id
            if bool(gt_c.any().item()):
                gt_cf = gt_c.float()
                p_c = probs_valid[:, cls_id]
                inter = (p_c * gt_cf).sum()
                denom = p_c.sum() + gt_cf.sum()
                present_dices.append(1.0 - (2.0 * inter + self.eps) / (denom + self.eps))

        loss_dice = torch.stack(present_dices).mean() if present_dices else zero
        loss = self.zone_ce_weight * loss_ce + self.zone_dice_weight * loss_dice
        return loss, n_valid_px

    def _compute_hydro_loss(
        self,
        hydro_logits: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, int]:
        logits_f = hydro_logits.squeeze(1).float()
        zero = logits_f.reshape(-1)[:0].sum()

        hydro_valid = batch["hydro_obs_valid"].to(device=logits_f.device, dtype=torch.bool)
        n_valid_px = int(hydro_valid.sum().item())
        if n_valid_px == 0:
            return zero, 0

        hydro_target = batch["hydro_obs_target"].to(device=logits_f.device, dtype=torch.float32)
        pred_v = torch.sigmoid(logits_f[hydro_valid])
        tgt_v = hydro_target[hydro_valid]
        if self.hydro_intertidal_weight == 1.0:
            loss = F.smooth_l1_loss(
                pred_v,
                tgt_v,
                beta=self.hydro_smooth_l1_beta,
                reduction="mean",
            )
            return loss, n_valid_px

        loss_px = F.smooth_l1_loss(
            pred_v,
            tgt_v,
            beta=self.hydro_smooth_l1_beta,
            reduction="none",
        )
        if ("zone_valid" in batch) and ("zone_target" in batch):
            zone_valid = batch["zone_valid"].to(device=logits_f.device, dtype=torch.bool)
            zone_target = batch["zone_target"].to(device=logits_f.device, dtype=torch.long)
            intertidal_mask = (
                zone_valid
                & (zone_target != IGNORE_INDEX)
                & ((zone_target == 1) | (zone_target == 2))
            )
            intertidal_v = intertidal_mask[hydro_valid]
            w_v = torch.where(
                intertidal_v,
                torch.full_like(loss_px, self.hydro_intertidal_weight),
                torch.ones_like(loss_px),
            )
            loss = (w_v * loss_px).sum() / w_v.sum().clamp(min=self.eps)
        else:
            loss = loss_px.mean()
        return loss, n_valid_px

    def _compute_tide_aux_loss(
        self,
        tide_pred: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        pred_f = tide_pred.float()
        if self.lambda_tide_aux <= 0.0:
            return torch.zeros((), device=pred_f.device, dtype=torch.float32)

        zero = pred_f.reshape(-1)[:0].sum()
        fv = batch["frame_valid"].to(device=pred_f.device, dtype=torch.bool)
        tv = batch["tide_valid"].to(device=pred_f.device, dtype=torch.bool)
        mask = fv & tv
        if not bool(mask.any().item()):
            return zero

        tgt_h_norm = batch["tide_state"].to(device=pred_f.device, dtype=torch.float32)[..., 0]
        return F.smooth_l1_loss(
            pred_f[mask],
            tgt_h_norm[mask],
            beta=self.tide_aux_beta,
            reduction="mean",
        )

    def _compute_monotonicity_loss_with_stats(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, int, int]:
        logits_f = outputs["inund_logits"].float()
        zero = logits_f.reshape(-1)[:0].sum()
        b_sz, t_sz, h_sz, w_sz = logits_f.shape
        if t_sz < 2 or ("h_eff_m" not in batch):
            return zero, 0, 0

        dev = logits_f.device
        h_cpu = batch["h_eff_m"].detach().to(device="cpu", dtype=torch.float32)
        if h_cpu.shape != (b_sz, t_sz):
            return zero, 0, 0

        if "dh_dt_mh" in batch:
            dh_cpu = batch["dh_dt_mh"].detach().to(device="cpu", dtype=torch.float32)
        else:
            dh_cpu = torch.zeros((b_sz, t_sz), dtype=torch.float32)

        if "frame_valid" in batch:
            fv_cpu = batch["frame_valid"].detach().to(device="cpu", dtype=torch.bool)
        else:
            fv_cpu = torch.ones((b_sz, t_sz), dtype=torch.bool)

        if "tide_valid" in batch:
            tv_cpu = batch["tide_valid"].detach().to(device="cpu", dtype=torch.bool) & fv_cpu
        else:
            tv_cpu = fv_cpu.clone()

        if "s1_valid" in batch:
            s1_valid = batch["s1_valid"].to(device=dev, dtype=torch.bool)
        else:
            s1_valid = torch.ones((b_sz, t_sz, h_sz, w_sz), device=dev, dtype=torch.bool)

        if "coastal_conn" in batch:
            coastal_conn = batch["coastal_conn"].to(device=dev, dtype=torch.bool)
        else:
            coastal_conn = torch.ones((b_sz, h_sz, w_sz), device=dev, dtype=torch.bool)

        min_dh = float(self.mono_min_delta_h_m)
        cross_w = self.mono_cross_phase_weight
        eps_real = self.mono_real_eps
        slack_thr = self.slack_dh_dt_mh

        h_list = h_cpu.tolist()
        dh_list = dh_cpu.tolist()
        tv_list = tv_cpu.tolist()

        cand_bi: List[int] = []
        cand_lo: List[int] = []
        cand_hi: List[int] = []
        cand_w: List[float] = []

        for bi in range(b_sz):
            tv_b = tv_list[bi]
            h_b = h_list[bi]
            dh_b = dh_list[bi]
            for lo in range(t_sz):
                if not tv_b[lo]:
                    continue
                h_lo = float(h_b[lo])
                dh_lo = float(dh_b[lo])
                if not (math.isfinite(h_lo) and math.isfinite(dh_lo)):
                    continue
                for hi in range(t_sz):
                    if hi == lo or (not tv_b[hi]):
                        continue
                    h_hi = float(h_b[hi])
                    dh_hi = float(dh_b[hi])
                    if not (math.isfinite(h_hi) and math.isfinite(dh_hi)):
                        continue
                    if (h_hi - h_lo) < min_dh:
                        continue
                    same_phase = is_same_phase_or_both_slack(
                        dh_lo, dh_hi, slack_dh_dt_mh=slack_thr
                    )
                    pair_w = 1.0 if same_phase else cross_w
                    if pair_w <= 0.0:
                        continue
                    cand_bi.append(bi)
                    cand_lo.append(lo)
                    cand_hi.append(hi)
                    cand_w.append(float(pair_w))

        if not cand_bi:
            return zero, 0, 0

        bi_idx = torch.tensor(cand_bi, device=dev, dtype=torch.long)
        lo_idx = torch.tensor(cand_lo, device=dev, dtype=torch.long)
        hi_idx = torch.tensor(cand_hi, device=dev, dtype=torch.long)
        pair_masks = s1_valid[bi_idx, lo_idx] & s1_valid[bi_idx, hi_idx] & coastal_conn[bi_idx]
        pair_counts = pair_masks.flatten(1).sum(dim=1).detach().cpu().tolist()

        weighted_sum = zero
        weight_total = 0.0
        n_pairs = 0
        n_px = 0

        for pi, cnt_raw in enumerate(pair_counts):
            cnt = int(cnt_raw)
            if cnt == 0:
                continue
            bi = cand_bi[pi]
            lo = cand_lo[pi]
            hi = cand_hi[pi]
            pair_w = cand_w[pi]
            m = pair_masks[pi]
            p_lo = torch.sigmoid(logits_f[bi, lo][m])
            p_hi = torch.sigmoid(logits_f[bi, hi][m])
            pair_loss = F.relu(p_lo - p_hi - eps_real).mean()
            weighted_sum = weighted_sum + pair_w * pair_loss
            weight_total += pair_w
            n_pairs += 1
            n_px += cnt

        if n_pairs == 0 or weight_total <= 0.0:
            return zero, 0, 0
        return weighted_sum / float(weight_total), n_pairs, n_px

    def compute_monotonicity_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        loss_mono, _n_pairs, _n_px = self._compute_monotonicity_loss_with_stats(outputs, batch)
        return loss_mono

    @staticmethod
    def compute_counterfactual_mono_loss(
        z_lo: torch.Tensor,
        z_hi: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        return compute_counterfactual_mono_loss(z_lo, z_hi, mask)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        *,
        lambda_mono_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_inund, n_inund = self._compute_inund_loss(outputs["inund_logits"], batch)
        loss_zone, n_zone = self._compute_zone_loss(outputs["zone_logits"], batch)
        loss_hydro, n_hydro = self._compute_hydro_loss(outputs["hydro_logits"], batch)
        loss_tide_aux = self._compute_tide_aux_loss(outputs["tide_pred"], batch)

        eff_lambda_mono = (
            self.lambda_mono if lambda_mono_override is None else float(lambda_mono_override)
        )
        if eff_lambda_mono > 0.0:
            loss_mono, n_mono_pairs, n_mono_px = self._compute_monotonicity_loss_with_stats(
                outputs, batch
            )
        else:
            loss_mono = torch.zeros((), device=outputs["inund_logits"].device, dtype=torch.float32)
            n_mono_pairs = 0
            n_mono_px = 0

        total = (
            self.lambda_inund * loss_inund
            + self.lambda_zone * loss_zone
            + self.lambda_hydro * loss_hydro
            + self.lambda_tide_aux * loss_tide_aux
            + eff_lambda_mono * loss_mono
        )

        stats: Dict[str, float] = {
            "total": float(total.detach().item()),
            "inund": float(loss_inund.detach().item()),
            "zone": float(loss_zone.detach().item()),
            "hydro": float(loss_hydro.detach().item()),
            "tide_aux": float(loss_tide_aux.detach().item()),
            "mono": float(loss_mono.detach().item()),
            "inund_valid_px": float(n_inund),
            "zone_valid_px": float(n_zone),
            "hydro_valid_px": float(n_hydro),
            "mono_real_pairs": float(n_mono_pairs),
            "mono_real_px": float(n_mono_px),
        }
        return total, stats
