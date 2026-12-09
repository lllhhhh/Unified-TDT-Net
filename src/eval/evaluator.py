"""Multi-task evaluation, within-pixel tAUC, monotonicity violation rate, and interventions."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.labels import (
    IGNORE_INDEX,
    ZONE_NAMES,
    encode_tide_state,
    is_same_phase_or_both_slack,
)
from src.device import autocast_context

S2_REF_BATCH_KEYS: Tuple[str, ...] = (
    "s2_ref",
    "s2_valid",
    "s2_tide_state",
    "s2_tide_valid",
    "s2_present",
)
HIGH_TIDE_SHIFT_THRESHOLD_M: float = 0.50
_AUC_MAX_SAMPLES: int = 200_000
_AUC_SUBSAMPLE_SEED: int = 12345
_ORACLE_THR_GRID: np.ndarray = np.round(np.linspace(0.05, 0.95, 19), 6)

def _safe_div(num: float, den: float) -> Optional[float]:
    if den <= 0.0:
        return None
    return float(num / den)

def _compute_regression_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, Any]:
    n = int(pred.size)
    if n == 0 or (not np.all(np.isfinite(pred))) or (not np.all(np.isfinite(gt))):
        return {
            "n_px": n,
            "mae": None,
            "rmse": None,
            "r2": None,
            "pearson_r": None,
            "spearman_rho": None,
        }
    p = pred.astype(np.float64, copy=False)
    y = gt.astype(np.float64, copy=False)
    diff = p - y
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    ss_res = float(np.sum(diff * diff))
    y_mean = float(np.mean(y))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None

    if n >= 2 and float(np.std(p)) > 1e-12 and float(np.std(y)) > 1e-12:
        r_val = float(scipy_stats.pearsonr(p, y)[0])
        rho_val = float(scipy_stats.spearmanr(p, y)[0])
        pearson_r = r_val if np.isfinite(r_val) else None
        spearman_rho = rho_val if np.isfinite(rho_val) else None
    else:
        pearson_r = None
        spearman_rho = None

    return {
        "n_px": n,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
    }

def _compute_binary_prob_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Dict[str, Any]:
    n = int(probs.size)
    if n == 0:
        return {
            "n_px": 0,
            "pos_rate": None,
            "pred_mean": None,
            "pred_std": None,
            "iou": None,
            "f1": None,
            "precision": None,
            "recall": None,
            "brier": None,
            "ece_10": None,
            "pr_auc": None,
            "roc_auc": None,
            "auc_n_eval_px": 0,
            "best_iou": None,
            "best_thr": None,
            "best_iou_is_test_oracle": True,
            "best_iou_grid_points": int(_ORACLE_THR_GRID.size),
        }
    p = probs.astype(np.float64, copy=False)
    y = (targets >= 0.5)
    pred_bin = p >= float(threshold)

    tp = int(np.sum(pred_bin & y))
    fp = int(np.sum(pred_bin & (~y)))
    fn = int(np.sum((~pred_bin) & y))

    iou = _safe_div(tp, tp + fp + fn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
    yf = y.astype(np.float64)
    brier = float(np.mean((p - yf) ** 2))

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for bi in range(int(n_bins)):
        lo, hi = edges[bi], edges[bi + 1]
        if bi == int(n_bins) - 1:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            acc_b = float(np.mean(yf[in_bin]))
            conf_b = float(np.mean(p[in_bin]))
            ece += (cnt / float(n)) * abs(acc_b - conf_b)

    n_pos_total = int(np.sum(y))
    pr_auc: Optional[float] = None
    roc_auc: Optional[float] = None
    auc_n_eval_px: int = 0
    if 0 < n_pos_total < n and np.all(np.isfinite(p)):
        if n > _AUC_MAX_SAMPLES:
            rng = np.random.default_rng(_AUC_SUBSAMPLE_SEED)
            idx = rng.choice(n, size=_AUC_MAX_SAMPLES, replace=False)
            p_auc = p[idx]
            y_auc = y[idx]
        else:
            p_auc = p
            y_auc = y
        n_pos_sub = int(np.sum(y_auc))
        if 0 < n_pos_sub < int(y_auc.size):
            auc_n_eval_px = int(y_auc.size)
            y_int = y_auc.astype(np.int32, copy=False)
            ap_val = float(average_precision_score(y_int, p_auc))
            roc_val = float(roc_auc_score(y_int, p_auc))
            pr_auc = ap_val if math.isfinite(ap_val) else None
            roc_auc = roc_val if math.isfinite(roc_val) else None

    best_iou: Optional[float] = None
    best_thr: Optional[float] = None
    if np.all(np.isfinite(p)):
        bin_idx = np.searchsorted(_ORACLE_THR_GRID, p, side="right")
        n_bins_thr = int(_ORACLE_THR_GRID.size) + 1
        cnt_all = np.bincount(bin_idx, minlength=n_bins_thr).astype(np.int64)
        cnt_pos = np.bincount(bin_idx[y], minlength=n_bins_thr).astype(np.int64)
        cum_pred = np.cumsum(cnt_all[::-1])[::-1][1:]
        cum_tp = np.cumsum(cnt_pos[::-1])[::-1][1:]
        for j in range(int(_ORACLE_THR_GRID.size)):
            tp_j = int(cum_tp[j])
            pred_j = int(cum_pred[j])
            union_j = pred_j + n_pos_total - tp_j
            if union_j <= 0:
                continue
            iou_j = float(tp_j / union_j)
            if best_iou is None or iou_j > best_iou + 1e-12:
                best_iou = iou_j
                best_thr = float(_ORACLE_THR_GRID[j])

    return {
        "n_px": n,
        "pos_rate": float(np.mean(yf)),
        "pred_mean": float(np.mean(p)),
        "pred_std": float(np.std(p)),
        "iou": iou,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "brier": brier,
        "ece_10": float(ece),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "auc_n_eval_px": int(auc_n_eval_px),
        "best_iou": best_iou,
        "best_thr": best_thr,
        "best_iou_is_test_oracle": True,
        "best_iou_grid_points": int(_ORACLE_THR_GRID.size),
    }

def _extract_s2_ref_kwargs(
    model: nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    if not bool(getattr(model, "supports_s2_ref", False)):
        return {}
    out: Dict[str, torch.Tensor] = {}
    for k in S2_REF_BATCH_KEYS:
        val = batch.get(k)
        if val is not None:
            out[k] = val.to(device=device, non_blocking=False)
    return out

def _slice_s2_ref_item(
    model: nn.Module,
    batch: Dict[str, Any],
    bi: int,
    *,
    clone: bool = False,
) -> Optional[Dict[str, torch.Tensor]]:
    if not bool(getattr(model, "supports_s2_ref", False)):
        return None
    item: Dict[str, torch.Tensor] = {}
    for k in S2_REF_BATCH_KEYS:
        val = batch.get(k)
        if val is not None:
            sliced = val[bi : bi + 1]
            item[k] = sliced.clone() if clone else sliced
    return item if item else None

def _repeat_s2_ref_item(
    s2_item: Optional[Dict[str, torch.Tensor]],
    n_rep: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    if not s2_item:
        return {}
    out: Dict[str, torch.Tensor] = {}
    for k, t in s2_item.items():
        expand_shape = (int(n_rep),) + (-1,) * (t.ndim - 1)
        out[k] = t.expand(*expand_shape).contiguous().to(device=device, non_blocking=False)
    return out

def _forward_batch(
    model: nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
    amp_enabled: bool,
) -> Dict[str, torch.Tensor]:
    s1 = batch["s1"].to(device=device, non_blocking=False)
    tide_state = batch["tide_state"].to(device=device, non_blocking=False)
    frame_valid = batch["frame_valid"].to(device=device, non_blocking=False)
    tide_valid = batch["tide_valid"].to(device=device, non_blocking=False)
    extra_kwargs: Dict[str, Any] = {}
    if bool(getattr(model, "accepts_raw_s1_inputs", False)):
        if "s1_valid" in batch:
            extra_kwargs["s1_valid"] = batch["s1_valid"].to(device=device, non_blocking=False)
        if "s1_raw_db" in batch:
            extra_kwargs["s1_raw_db"] = batch["s1_raw_db"].to(device=device, non_blocking=False)
    extra_kwargs.update(_extract_s2_ref_kwargs(model, batch, device))
    with autocast_context(device, enabled=amp_enabled):
        return model(s1, tide_state, frame_valid=frame_valid, tide_valid=tide_valid, **extra_kwargs)

def _new_static_acc() -> Dict[str, Any]:
    return {
        "n_valid_samples": 0,
        "n_skipped_all_padded_samples": 0,
        "has_nonfinite_preds": False,
        "n_nonfinite_pred_px": 0,
        "conf_mat": np.zeros((5, 5), dtype=np.int64),
        "hydro_pred_all": [],
        "hydro_gt_all": [],
        "hydro_pred_mg": [],
        "hydro_gt_mg": [],
        "hydro_pred_flat": [],
        "hydro_gt_flat": [],
        "hydro_pred_pioneer": [],
        "hydro_gt_pioneer": [],
        "hydro_pred_intertidal": [],
        "hydro_gt_intertidal": [],
    }

def _summarize_static_acc(acc: Dict[str, Any], supports_zone: bool) -> Dict[str, Any]:
    conf_mat = acc["conf_mat"]
    has_nonfinite = bool(acc.get("has_nonfinite_preds", False))
    per_class: Dict[str, Dict[str, Any]] = {}
    if supports_zone and (not has_nonfinite):
        total_px = int(conf_mat.sum())
        present_ious: List[float] = []
        present_f1s: List[float] = []
        for c in range(5):
            tp = int(conf_mat[c, c])
            fp = int(conf_mat[:, c].sum()) - tp
            fn = int(conf_mat[c, :].sum()) - tp
            support = int(conf_mat[c, :].sum())
            iou_c = _safe_div(tp, tp + fp + fn)
            f1_c = _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
            if support > 0 and iou_c is not None and f1_c is not None:
                present_ious.append(iou_c)
                present_f1s.append(f1_c)
            per_class[f"C{c}"] = {
                "name": ZONE_NAMES[c],
                "support_px": support,
                "iou": iou_c,
                "f1": f1_c,
            }
        zone_miou = float(np.mean(present_ious)) if present_ious else None
        zone_mf1 = float(np.mean(present_f1s)) if present_f1s else None
        zone_oa = _safe_div(float(np.trace(conf_mat)), float(total_px))
        if total_px > 0:
            po = float(np.trace(conf_mat)) / float(total_px)
            row_sum = conf_mat.sum(axis=1).astype(np.float64)
            col_sum = conf_mat.sum(axis=0).astype(np.float64)
            pe = float(np.sum(row_sum * col_sum)) / float(total_px * total_px)
            zone_kappa = float((po - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else 0.0
        else:
            zone_kappa = None
    else:
        for c in range(5):
            per_class[f"C{c}"] = {"name": ZONE_NAMES[c], "support_px": 0, "iou": None, "f1": None}
        zone_miou = None
        zone_mf1 = None
        zone_oa = None
        zone_kappa = None

    p_all = np.concatenate(acc["hydro_pred_all"]) if acc["hydro_pred_all"] else np.zeros((0,), dtype=np.float32)
    g_all = np.concatenate(acc["hydro_gt_all"]) if acc["hydro_gt_all"] else np.zeros((0,), dtype=np.float32)
    p_mg = np.concatenate(acc["hydro_pred_mg"]) if acc["hydro_pred_mg"] else np.zeros((0,), dtype=np.float32)
    g_mg = np.concatenate(acc["hydro_gt_mg"]) if acc["hydro_gt_mg"] else np.zeros((0,), dtype=np.float32)
    p_fl = np.concatenate(acc["hydro_pred_flat"]) if acc["hydro_pred_flat"] else np.zeros((0,), dtype=np.float32)
    g_fl = np.concatenate(acc["hydro_gt_flat"]) if acc["hydro_gt_flat"] else np.zeros((0,), dtype=np.float32)
    p_pi = np.concatenate(acc["hydro_pred_pioneer"]) if acc["hydro_pred_pioneer"] else np.zeros((0,), dtype=np.float32)
    g_pi = np.concatenate(acc["hydro_gt_pioneer"]) if acc["hydro_gt_pioneer"] else np.zeros((0,), dtype=np.float32)
    p_it = np.concatenate(acc["hydro_pred_intertidal"]) if acc["hydro_pred_intertidal"] else np.zeros((0,), dtype=np.float32)
    g_it = np.concatenate(acc["hydro_gt_intertidal"]) if acc["hydro_gt_intertidal"] else np.zeros((0,), dtype=np.float32)

    hydro_global = _compute_regression_metrics(p_all, g_all)
    hydro_mangrove = _compute_regression_metrics(p_mg, g_mg)
    hydro_flat = _compute_regression_metrics(p_fl, g_fl)
    hydro_pioneer = _compute_regression_metrics(p_pi, g_pi)
    hydro_intertidal = _compute_regression_metrics(p_it, g_it)

    hydro_mae = None if has_nonfinite else hydro_global["mae"]
    zone_ok = zone_miou is not None and np.isfinite(float(zone_miou))
    hydro_ok = hydro_mae is not None and np.isfinite(float(hydro_mae))

    if has_nonfinite or int(acc["n_valid_samples"]) <= 0:
        val_selection_score: Optional[float] = None
    elif supports_zone and zone_ok and hydro_ok:
        val_selection_score = float(0.7 * float(zone_miou) + 0.3 * max(0.0, 1.0 - float(hydro_mae)))
    elif (not supports_zone) and hydro_ok:
        val_selection_score = float(max(0.0, 1.0 - float(hydro_mae)))
    else:
        val_selection_score = None

    return {
        "n_valid_samples": int(acc["n_valid_samples"]),
        "n_skipped_all_padded_samples": int(acc["n_skipped_all_padded_samples"]),
        "has_nonfinite_preds": has_nonfinite,
        "n_nonfinite_pred_px": int(acc.get("n_nonfinite_pred_px", 0)),
        "supports_zone": supports_zone,
        "confusion_matrix": conf_mat.tolist(),
        "per_class": per_class,
        "zone_mIoU": zone_miou,
        "zone_mF1": zone_mf1,
        "zone_OA": zone_oa,
        "zone_Kappa": zone_kappa,
        "hydro": {
            "global": hydro_global,
            "mangrove_C2_C3": hydro_mangrove,
            "intertidal_flat_C1": hydro_flat,
            "pioneer_mangrove_C2": hydro_pioneer,
            "intertidal_C1_C2": hydro_intertidal,
        },
        "hydro_mae": hydro_mae,
        "val_selection_score": val_selection_score,
    }

@torch.no_grad()
def evaluate_static_tasks(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    *,
    amp_enabled: bool = True,
) -> Dict[str, Any]:
    model.eval()
    supports_zone = bool(getattr(model, "supports_zone", True))

    global_acc = _new_static_acc()
    site_accs: Dict[str, Dict[str, Any]] = {}

    for batch in loader:
        if not batch:
            continue
        fv_any = batch["frame_valid"].cpu().numpy().astype(bool).any(axis=1)
        metas = batch.get("meta")
        b_sz = int(fv_any.shape[0])

        if not fv_any.any():
            for bi in range(b_sz):
                sname = str(metas[bi]["site"]) if (metas is not None and bi < len(metas) and "site" in metas[bi]) else "default"
                s_acc = site_accs.setdefault(sname, _new_static_acc())
                global_acc["n_skipped_all_padded_samples"] += 1
                s_acc["n_skipped_all_padded_samples"] += 1
            continue

        outputs = _forward_batch(model, batch, device, amp_enabled=amp_enabled)
        zone_logits_all = outputs["zone_logits"].float().cpu().numpy() if supports_zone else None
        hydro_logits_all = outputs["hydro_logits"].squeeze(1).float().cpu().numpy()
        hydro_pred_all = torch.sigmoid(outputs["hydro_logits"].squeeze(1).float()).cpu().numpy()

        zone_tgt_all = batch["zone_target"].cpu().numpy()
        zone_val_all = batch["zone_valid"].cpu().numpy().astype(bool)
        hydro_val_all = batch["hydro_obs_valid"].cpu().numpy().astype(bool)
        hydro_gt_all = batch["hydro_obs_target"].cpu().numpy()

        for bi in range(b_sz):
            sname = str(metas[bi]["site"]) if (metas is not None and bi < len(metas) and "site" in metas[bi]) else "default"
            s_acc = site_accs.setdefault(sname, _new_static_acc())
            if not bool(fv_any[bi]):
                global_acc["n_skipped_all_padded_samples"] += 1
                s_acc["n_skipped_all_padded_samples"] += 1
                continue

            global_acc["n_valid_samples"] += 1
            s_acc["n_valid_samples"] += 1

            zt = zone_tgt_all[bi]
            zv = zone_val_all[bi]
            valid_z = zv & (zt >= 0) & (zt < 5) & (zt != IGNORE_INDEX)
            if supports_zone and zone_logits_all is not None and valid_z.any():
                z_log = zone_logits_all[bi]
                z_nonfin = (~np.all(np.isfinite(z_log), axis=0)) & valid_z
                n_znf = int(z_nonfin.sum())
                if n_znf > 0:
                    global_acc["has_nonfinite_preds"] = True
                    global_acc["n_nonfinite_pred_px"] += n_znf
                    s_acc["has_nonfinite_preds"] = True
                    s_acc["n_nonfinite_pred_px"] += n_znf
                else:
                    pred_cls = np.argmax(z_log, axis=0)
                    gt_flat = zt[valid_z].astype(np.int64)
                    pr_flat = pred_cls[valid_z].astype(np.int64)
                    cm_inc = np.bincount(gt_flat * 5 + pr_flat, minlength=25).reshape(5, 5)
                    global_acc["conf_mat"] += cm_inc
                    s_acc["conf_mat"] += cm_inc

            hv = hydro_val_all[bi]
            if hv.any():
                hl = hydro_logits_all[bi]
                hp = hydro_pred_all[bi]
                hg = hydro_gt_all[bi]
                h_nonfin = ((~np.isfinite(hl)) | (~np.isfinite(hp))) & hv
                n_hnf = int(h_nonfin.sum())
                if n_hnf > 0:
                    global_acc["has_nonfinite_preds"] = True
                    global_acc["n_nonfinite_pred_px"] += n_hnf
                    s_acc["has_nonfinite_preds"] = True
                    s_acc["n_nonfinite_pred_px"] += n_hnf
                hp_v = hp[hv].astype(np.float32)
                hg_v = hg[hv].astype(np.float32)
                global_acc["hydro_pred_all"].append(hp_v)
                global_acc["hydro_gt_all"].append(hg_v)
                s_acc["hydro_pred_all"].append(hp_v)
                s_acc["hydro_gt_all"].append(hg_v)

                mg_m = hv & valid_z & ((zt == 2) | (zt == 3))
                if mg_m.any():
                    hp_mg = hp[mg_m].astype(np.float32)
                    hg_mg = hg[mg_m].astype(np.float32)
                    global_acc["hydro_pred_mg"].append(hp_mg)
                    global_acc["hydro_gt_mg"].append(hg_mg)
                    s_acc["hydro_pred_mg"].append(hp_mg)
                    s_acc["hydro_gt_mg"].append(hg_mg)

                flat_m = hv & valid_z & (zt == 1)
                if flat_m.any():
                    hp_fl = hp[flat_m].astype(np.float32)
                    hg_fl = hg[flat_m].astype(np.float32)
                    global_acc["hydro_pred_flat"].append(hp_fl)
                    global_acc["hydro_gt_flat"].append(hg_fl)
                    s_acc["hydro_pred_flat"].append(hp_fl)
                    s_acc["hydro_gt_flat"].append(hg_fl)

                pioneer_m = hv & valid_z & (zt == 2)
                if pioneer_m.any():
                    hp_pi = hp[pioneer_m].astype(np.float32)
                    hg_pi = hg[pioneer_m].astype(np.float32)
                    global_acc["hydro_pred_pioneer"].append(hp_pi)
                    global_acc["hydro_gt_pioneer"].append(hg_pi)
                    s_acc["hydro_pred_pioneer"].append(hp_pi)
                    s_acc["hydro_gt_pioneer"].append(hg_pi)

                intertidal_m = hv & valid_z & ((zt == 1) | (zt == 2))
                if intertidal_m.any():
                    hp_it = hp[intertidal_m].astype(np.float32)
                    hg_it = hg[intertidal_m].astype(np.float32)
                    global_acc["hydro_pred_intertidal"].append(hp_it)
                    global_acc["hydro_gt_intertidal"].append(hg_it)
                    s_acc["hydro_pred_intertidal"].append(hp_it)
                    s_acc["hydro_gt_intertidal"].append(hg_it)

    summary = _summarize_static_acc(global_acc, supports_zone=supports_zone)
    per_site: Dict[str, Dict[str, Any]] = {
        sname: _summarize_static_acc(acc, supports_zone=supports_zone)
        for sname, acc in site_accs.items()
    }
    valid_site_scores = [
        float(d["val_selection_score"])
        for d in per_site.values()
        if d["val_selection_score"] is not None and np.isfinite(float(d["val_selection_score"]))
    ]
    val_missing_sites = [
        sname for sname, d in per_site.items() if d["val_selection_score"] is None
    ]
    if global_acc["has_nonfinite_preds"]:
        site_macro_score: Optional[float] = None
    else:
        site_macro_score = float(np.mean(valid_site_scores)) if valid_site_scores else None

    summary["per_site"] = per_site
    summary["val_missing_sites"] = val_missing_sites
    summary["site_macro_val_selection_score"] = site_macro_score
    return summary

class _WithinPixelAcc:

    def __init__(self) -> None:
        self._site_to_id: Dict[str, int] = {}
        self._site_stride_w: Dict[int, int] = {}
        self._scene_to_id: Dict[Tuple[int, str], int] = {}
        self._scene_h: List[float] = []
        self._donor_to_id: Dict[Tuple[int, str], int] = {}
        self._site_chunks: List[np.ndarray] = []
        self._coord_chunks: List[np.ndarray] = []
        self._scene_chunks: List[np.ndarray] = []
        self._donor_chunks: List[np.ndarray] = []
        self._prob_chunks: List[np.ndarray] = []
        self._y_chunks: List[np.ndarray] = []

    def update(
        self,
        *,
        site: str,
        patch_yx: Tuple[int, int],
        scene_id: str,
        donor_scene_id: Optional[str],
        h_val: float,
        probs_2d: np.ndarray,
        tgts_2d: np.ndarray,
        mask_2d: np.ndarray,
        grid_width: Optional[int] = None,
    ) -> None:
        if donor_scene_id is None or str(donor_scene_id) == "" or (not mask_2d.any()):
            return
        ys, xs = np.nonzero(mask_2d)
        n = int(ys.size)
        if n == 0:
            return
        pv32 = probs_2d[ys, xs].astype(np.float32, copy=False)
        fin = np.isfinite(pv32)
        if not fin.any():
            return
        if not fin.all():
            ys = ys[fin]
            xs = xs[fin]
            pv32 = pv32[fin]
            n = int(ys.size)
        pv32 = pv32.astype(np.float32, copy=False)
        yv = (tgts_2d[ys, xs] >= 0.5).astype(np.uint8, copy=False)

        s_uid = self._site_to_id.setdefault(str(site), len(self._site_to_id))
        if s_uid not in self._site_stride_w:
            self._site_stride_w[s_uid] = (
                int(grid_width) if (grid_width is not None and int(grid_width) > 0) else 32768
            )
        stride_w = self._site_stride_w[s_uid]

        sc_key = (s_uid, str(scene_id))
        hf = float(h_val) if math.isfinite(float(h_val)) else float("nan")
        if sc_key in self._scene_to_id:
            sc_uid = self._scene_to_id[sc_key]
            if (not math.isfinite(self._scene_h[sc_uid])) and math.isfinite(hf):
                self._scene_h[sc_uid] = hf
        else:
            sc_uid = len(self._scene_to_id)
            self._scene_to_id[sc_key] = sc_uid
            self._scene_h.append(hf)

        dn_key = (s_uid, str(donor_scene_id))
        dn_uid = self._donor_to_id.setdefault(dn_key, len(self._donor_to_id))

        y0, x0 = int(patch_yx[0]), int(patch_yx[1])
        abs_y = ys.astype(np.int64) + y0
        abs_x = xs.astype(np.int64) + x0
        coord_key = (abs_y * np.int64(stride_w) + abs_x).astype(np.int32, copy=False)

        s_dtype = np.int16 if s_uid < 32767 else np.int32
        sc_dtype = np.int16 if sc_uid < 32767 else np.int32
        dn_dtype = np.int16 if dn_uid < 32767 else np.int32

        self._site_chunks.append(np.full((n,), s_uid, dtype=s_dtype))
        self._coord_chunks.append(coord_key)
        self._scene_chunks.append(np.full((n,), sc_uid, dtype=sc_dtype))
        self._donor_chunks.append(np.full((n,), dn_uid, dtype=dn_dtype))
        self._prob_chunks.append(pv32)
        self._y_chunks.append(yv)

    def finalize(self) -> Dict[str, Any]:
        empty: Dict[str, Any] = {
            "n_dyn_px": 0,
            "n_wet_dry_pairs": 0,
            "n_unique_donors_used": 0,
            "temporal_concordance": None,
            "mean_dp_wet_minus_dry": None,
            "oracle_tide_concordance": None,
        }
        if not self._coord_chunks:
            return empty

        site_arr = np.concatenate(self._site_chunks)
        coord_arr = np.concatenate(self._coord_chunks)
        scene_arr = np.concatenate(self._scene_chunks)
        donor_arr = np.concatenate(self._donor_chunks)
        prob_arr = np.concatenate(self._prob_chunks)
        y_arr = np.concatenate(self._y_chunks)
        scene_h_arr = np.asarray(self._scene_h, dtype=np.float64)

        order = np.lexsort((scene_arr, coord_arr, site_arr))
        site_arr = site_arr[order]
        coord_arr = coord_arr[order]
        scene_arr = scene_arr[order]
        donor_arr = donor_arr[order]
        prob_arr = prob_arr[order]
        y_arr = y_arr[order]

        n_all = int(site_arr.size)
        if n_all < 2:
            return empty

        keep = np.ones((n_all,), dtype=bool)
        keep[1:] = (
            (site_arr[1:] != site_arr[:-1])
            | (coord_arr[1:] != coord_arr[:-1])
            | (scene_arr[1:] != scene_arr[:-1])
        )
        if not keep.all():
            site_arr = site_arr[keep]
            coord_arr = coord_arr[keep]
            scene_arr = scene_arr[keep]
            donor_arr = donor_arr[keep]
            prob_arr = prob_arr[keep]
            y_arr = y_arr[keep]

        n_dedup = int(site_arr.size)
        if n_dedup < 2:
            return empty

        new_px = np.ones((n_dedup,), dtype=bool)
        new_px[1:] = (site_arr[1:] != site_arr[:-1]) | (coord_arr[1:] != coord_arr[:-1])
        starts = np.nonzero(new_px)[0]
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = n_dedup

        n_obs = ends - starts
        sum_y = np.add.reduceat(y_arr.astype(np.int32), starts)
        cand_blocks = np.nonzero((n_obs >= 2) & (sum_y > 0) & (sum_y < n_obs))[0]
        if cand_blocks.size == 0:
            return empty

        n_dyn_px = 0
        n_pairs_total = 0
        sum_conc = 0.0
        sum_dp = 0.0
        n_tide_pairs = 0
        sum_tide_conc = 0.0
        used_donors: set = set()

        for blk_i in cand_blocks.tolist():
            s = int(starts[blk_i])
            e = int(ends[blk_i])
            y_blk = y_arr[s:e]
            d_blk = donor_arr[s:e]
            p_blk = prob_arr[s:e]
            sc_blk = scene_arr[s:e]
            h_blk = scene_h_arr[sc_blk]

            w_idx = np.nonzero(y_blk == 1)[0]
            d_idx = np.nonzero(y_blk == 0)[0]
            diff_donor = d_blk[w_idx, None] != d_blk[None, d_idx]
            if not diff_donor.any():
                continue

            wi, di = np.nonzero(diff_donor)
            ww = w_idx[wi]
            dd = d_idx[di]
            n_p = int(ww.size)
            if n_p == 0:
                continue

            dp = p_blk[ww].astype(np.float64) - p_blk[dd].astype(np.float64)
            conc = np.where(np.abs(dp) <= 1e-7, 0.5, np.where(dp > 1e-7, 1.0, 0.0))

            n_dyn_px += 1
            n_pairs_total += n_p
            sum_conc += float(np.sum(conc))
            sum_dp += float(np.sum(dp))
            used_donors.update(d_blk[ww].tolist())
            used_donors.update(d_blk[dd].tolist())

            dh = h_blk[ww] - h_blk[dd]
            fin_dh = np.isfinite(dh)
            if fin_dh.any():
                dh_v = dh[fin_dh]
                tc = np.where(np.abs(dh_v) <= 1e-7, 0.5, np.where(dh_v > 1e-7, 1.0, 0.0))
                n_tide_pairs += int(dh_v.size)
                sum_tide_conc += float(np.sum(tc))

        if n_pairs_total == 0:
            return empty

        return {
            "n_dyn_px": int(n_dyn_px),
            "n_wet_dry_pairs": int(n_pairs_total),
            "n_unique_donors_used": int(len(used_donors)),
            "temporal_concordance": float(sum_conc / n_pairs_total),
            "mean_dp_wet_minus_dry": float(sum_dp / n_pairs_total),
            "oracle_tide_concordance": (
                float(sum_tide_conc / n_tide_pairs) if n_tide_pairs > 0 else None
            ),
        }

@torch.no_grad()
def evaluate_dynamic_inundation(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    *,
    donor_summary: Optional[Dict[str, Any]] = None,
    amp_enabled: bool = True,
) -> Dict[str, Any]:
    model.eval()
    is_static_only = bool(getattr(model, "is_static_only", False))
    eff_amp = False if is_static_only else bool(amp_enabled)
    ds_eval = getattr(loader, "dataset", None)
    if donor_summary is None and ds_eval is not None and hasattr(ds_eval, "get_donor_summary"):
        donor_summary = ds_eval.get_donor_summary()

    known_site_names = list(getattr(ds_eval, "site_names", []) or [])
    single_site_name: Optional[str] = known_site_names[0] if len(known_site_names) == 1 else None
    site_widths: Dict[str, int] = {}
    if ds_eval is not None and hasattr(ds_eval, "_site_handles"):
        for sn, hnd in ds_eval._site_handles.items():
            zroot_s = hnd.get("zroot")
            if zroot_s is not None and "width" in zroot_s.attrs:
                site_widths[str(sn)] = int(zroot_s.attrs["width"])

    probs_all: List[np.ndarray] = []
    tgts_all: List[np.ndarray] = []
    zone_probs: Dict[str, List[np.ndarray]] = {"C1": [], "C2": [], "C3": [], "C1_C2": []}
    zone_tgts: Dict[str, List[np.ndarray]] = {"C1": [], "C2": [], "C3": [], "C1_C2": []}

    site_probs: Dict[str, List[np.ndarray]] = {}
    site_tgts: Dict[str, List[np.ndarray]] = {}
    site_zone_probs: Dict[str, Dict[str, List[np.ndarray]]] = {}
    site_zone_tgts: Dict[str, Dict[str, List[np.ndarray]]] = {}

    wp_global: Dict[str, _WithinPixelAcc] = {
        "C1": _WithinPixelAcc(),
        "C2": _WithinPixelAcc(),
        "C1_C2": _WithinPixelAcc(),
    }
    wp_per_site: Dict[str, Dict[str, _WithinPixelAcc]] = {}

    shift_probs: Dict[str, List[np.ndarray]] = {"C1": [], "C2": [], "C1_C2": []}
    shift_tgts: Dict[str, List[np.ndarray]] = {"C1": [], "C2": [], "C1_C2": []}
    shift_wp: Dict[str, _WithinPixelAcc] = {
        "C1": _WithinPixelAcc(),
        "C2": _WithinPixelAcc(),
        "C1_C2": _WithinPixelAcc(),
    }
    shift_frame_keys: set = set()
    static_patch_prob_cache: Dict[Tuple[str, Tuple[int, int]], np.ndarray] = {}

    for batch in loader:
        if not batch:
            continue
        tgts = batch["inund_target"].cpu().numpy()
        fv_bt = batch["frame_valid"].cpu().numpy().astype(bool)
        tv_bt = batch["tide_valid"].cpu().numpy().astype(bool) if "tide_valid" in batch else fv_bt
        h_bt = batch["h_eff_m"].cpu().numpy() if "h_eff_m" in batch else None
        fv = fv_bt[:, :, None, None]
        valid = batch["inund_valid"].cpu().numpy().astype(bool) & fv
        if not valid.any():
            continue

        z_tgt = batch["zone_target"].cpu().numpy()
        z_val = batch["zone_valid"].cpu().numpy().astype(bool)
        metas = batch.get("meta")

        if is_static_only:
            b_sz, t_sz, h_px, w_px = tgts.shape
            probs = np.zeros((b_sz, t_sz, h_px, w_px), dtype=np.float32)
            for bi in range(b_sz):
                if not valid[bi].any():
                    continue
                meta_bi = metas[bi] if (metas is not None and bi < len(metas)) else {}
                sname_bi = str(meta_bi["site"]) if "site" in meta_bi else "default"
                pyx_raw = meta_bi.get("patch_yx", (0, 0))
                cache_key = (sname_bi, (int(pyx_raw[0]), int(pyx_raw[1])))
                p_2d = static_patch_prob_cache.get(cache_key)
                if p_2d is None:
                    sub_batch: Dict[str, Any] = {
                        "s1": batch["s1"][bi : bi + 1, :1],
                        "tide_state": batch["tide_state"][bi : bi + 1, :1],
                        "frame_valid": torch.ones((1, 1), dtype=torch.bool),
                        "tide_valid": torch.ones((1, 1), dtype=torch.bool),
                    }
                    for sk in S2_REF_BATCH_KEYS:
                        if sk in batch and batch[sk] is not None:
                            sub_batch[sk] = batch[sk][bi : bi + 1]
                    out_st = _forward_batch(model, sub_batch, device, amp_enabled=False)
                    p_2d = (
                        torch.sigmoid(out_st["inund_logits"][0, 0].float())
                        .cpu()
                        .numpy()
                        .astype(np.float32, copy=False)
                    )
                    static_patch_prob_cache[cache_key] = p_2d
                probs[bi] = p_2d[None, :, :]
        else:
            outputs = _forward_batch(model, batch, device, amp_enabled=eff_amp)
            probs = torch.sigmoid(outputs["inund_logits"].float()).cpu().numpy()

        for bi in range(probs.shape[0]):
            vb = valid[bi]
            if not vb.any():
                continue
            meta = metas[bi] if (metas is not None and bi < len(metas)) else {}
            sname = str(meta["site"]) if "site" in meta else "default"
            patch_yx_raw = meta.get("patch_yx", (0, 0))
            patch_yx = (int(patch_yx_raw[0]), int(patch_yx_raw[1]))
            scene_ids_m = meta.get("scene_ids") or []
            donor_ids_m = meta.get("donor_scene_ids") or []
            cohort_h_list = meta.get("cohort_h_m")
            s2_ref_h_raw = (
                meta.get("s2_ref_cohort_h_m")
                if "s2_ref_cohort_h_m" in meta
                else meta.get("s2_ref_h_m")
            )
            s2_ref_h_val: Optional[float] = None
            if s2_ref_h_raw is not None:
                try:
                    tmp_h = float(s2_ref_h_raw)
                    if math.isfinite(tmp_h):
                        s2_ref_h_val = tmp_h
                except (TypeError, ValueError):
                    s2_ref_h_val = None

            pb = probs[bi][vb].astype(np.float32)
            yb = tgts[bi][vb].astype(np.float32)
            probs_all.append(pb)
            tgts_all.append(yb)
            site_probs.setdefault(sname, []).append(pb)
            site_tgts.setdefault(sname, []).append(yb)

            szp = site_zone_probs.setdefault(sname, {"C1": [], "C2": [], "C3": [], "C1_C2": []})
            szt = site_zone_tgts.setdefault(sname, {"C1": [], "C2": [], "C3": [], "C1_C2": []})
            z_val_b = z_val[bi]
            z_tgt_b = z_tgt[bi]
            z_masks_2d = {
                "C1": z_val_b & (z_tgt_b == 1),
                "C2": z_val_b & (z_tgt_b == 2),
                "C3": z_val_b & (z_tgt_b == 3),
                "C1_C2": z_val_b & ((z_tgt_b == 1) | (z_tgt_b == 2)),
            }
            for zk, zm2d in z_masks_2d.items():
                zm = vb & zm2d[None, :, :]
                if zm.any():
                    zp_b = probs[bi][zm].astype(np.float32)
                    zy_b = tgts[bi][zm].astype(np.float32)
                    zone_probs[zk].append(zp_b)
                    zone_tgts[zk].append(zy_b)
                    szp[zk].append(zp_b)
                    szt[zk].append(zy_b)

            skip_site_wp_dup = single_site_name is not None and sname == single_site_name
            s_wp = (
                None
                if skip_site_wp_dup
                else wp_per_site.setdefault(
                    sname,
                    {"C1": _WithinPixelAcc(), "C2": _WithinPixelAcc(), "C1_C2": _WithinPixelAcc()},
                )
            )
            g_w = site_widths.get(sname)

            for ti in range(probs.shape[1]):
                if not bool(fv_bt[bi, ti]):
                    continue
                v_t = vb[ti]
                if not v_t.any():
                    continue
                scene_id = str(scene_ids_m[ti]) if ti < len(scene_ids_m) else f"f{ti}"
                donor_id = donor_ids_m[ti] if ti < len(donor_ids_m) else None
                h_t = (
                    float(h_bt[bi, ti])
                    if (h_bt is not None and bool(tv_bt[bi, ti]) and math.isfinite(float(h_bt[bi, ti])))
                    else float("nan")
                )
                if isinstance(cohort_h_list, (list, tuple)) and ti < len(cohort_h_list):
                    ch_raw = cohort_h_list[ti]
                    if ch_raw is not None:
                        try:
                            ch_f = float(ch_raw)
                            h_cohort_t = ch_f if math.isfinite(ch_f) else float("nan")
                        except (TypeError, ValueError):
                            h_cohort_t = float("nan")
                    else:
                        h_cohort_t = float("nan")
                else:
                    h_cohort_t = h_t

                is_high_shift = bool(
                    s2_ref_h_val is not None
                    and math.isfinite(h_cohort_t)
                    and abs(h_cohort_t - s2_ref_h_val) >= HIGH_TIDE_SHIFT_THRESHOLD_M
                )
                if is_high_shift:
                    shift_frame_keys.add((sname, scene_id))

                p_t = probs[bi, ti]
                y_t = tgts[bi, ti]
                for zk in ("C1", "C2", "C1_C2"):
                    m_tz = v_t & z_masks_2d[zk]
                    if not m_tz.any():
                        continue
                    wp_global[zk].update(
                        site=sname,
                        patch_yx=patch_yx,
                        scene_id=scene_id,
                        donor_scene_id=donor_id,
                        h_val=h_cohort_t,
                        probs_2d=p_t,
                        tgts_2d=y_t,
                        mask_2d=m_tz,
                        grid_width=g_w,
                    )
                    if s_wp is not None:
                        s_wp[zk].update(
                            site=sname,
                            patch_yx=patch_yx,
                            scene_id=scene_id,
                            donor_scene_id=donor_id,
                            h_val=h_cohort_t,
                            probs_2d=p_t,
                            tgts_2d=y_t,
                            mask_2d=m_tz,
                            grid_width=g_w,
                        )
                    if is_high_shift:
                        shift_probs[zk].append(p_t[m_tz].astype(np.float32))
                        shift_tgts[zk].append(y_t[m_tz].astype(np.float32))
                        shift_wp[zk].update(
                            site=sname,
                            patch_yx=patch_yx,
                            scene_id=scene_id,
                            donor_scene_id=donor_id,
                            h_val=h_cohort_t,
                            probs_2d=p_t,
                            tgts_2d=y_t,
                            mask_2d=m_tz,
                            grid_width=g_w,
                        )

    p_cat = np.concatenate(probs_all) if probs_all else np.zeros((0,), dtype=np.float32)
    y_cat = np.concatenate(tgts_all) if tgts_all else np.zeros((0,), dtype=np.float32)

    overall = _compute_binary_prob_metrics(p_cat, y_cat)
    pred_prob_std = overall["pred_std"]
    collapse_warn = bool(pred_prob_std is None or float(pred_prob_std) < 0.02)

    by_zone: Dict[str, Dict[str, Any]] = {}
    for zk in ("C1", "C2", "C3", "C1_C2"):
        zp = np.concatenate(zone_probs[zk]) if zone_probs[zk] else np.zeros((0,), dtype=np.float32)
        zy = np.concatenate(zone_tgts[zk]) if zone_tgts[zk] else np.zeros((0,), dtype=np.float32)
        by_zone[zk] = _compute_binary_prob_metrics(zp, zy)

    within_pixel_out: Dict[str, Dict[str, Any]] = {
        zk: wp_global[zk].finalize() for zk in ("C1", "C2", "C1_C2")
    }

    shift_by_zone: Dict[str, Dict[str, Any]] = {}
    for zk in ("C1", "C2", "C1_C2"):
        sp_z = np.concatenate(shift_probs[zk]) if shift_probs[zk] else np.zeros((0,), dtype=np.float32)
        sy_z = np.concatenate(shift_tgts[zk]) if shift_tgts[zk] else np.zeros((0,), dtype=np.float32)
        shift_by_zone[zk] = _compute_binary_prob_metrics(sp_z, sy_z)
    high_tide_shift_subset = {
        "threshold_m": float(HIGH_TIDE_SHIFT_THRESHOLD_M),
        "n_shift_frames": int(len(shift_frame_keys)),
        "by_zone": shift_by_zone,
        "within_pixel": {zk: shift_wp[zk].finalize() for zk in ("C1", "C2", "C1_C2")},
    }

    donor_per_site = (
        donor_summary.get("per_site") if isinstance(donor_summary, dict) else None
    ) or {}
    all_site_names = sorted(set(site_probs.keys()) | set(donor_per_site.keys()))
    per_site_out: Dict[str, Dict[str, Any]] = {}
    eval_only_probs: List[np.ndarray] = []
    eval_only_tgts: List[np.ndarray] = []
    for sname in all_site_names:
        sp = np.concatenate(site_probs[sname]) if site_probs.get(sname) else np.zeros((0,), dtype=np.float32)
        sy = np.concatenate(site_tgts[sname]) if site_tgts.get(sname) else np.zeros((0,), dtype=np.float32)
        s_overall = _compute_binary_prob_metrics(sp, sy)
        s_by_zone = {}
        szp = site_zone_probs.get(sname, {"C1": [], "C2": [], "C3": [], "C1_C2": []})
        szt = site_zone_tgts.get(sname, {"C1": [], "C2": [], "C3": [], "C1_C2": []})
        for zk in ("C1", "C2", "C3", "C1_C2"):
            z_p = np.concatenate(szp[zk]) if szp[zk] else np.zeros((0,), dtype=np.float32)
            z_y = np.concatenate(szt[zk]) if szt[zk] else np.zeros((0,), dtype=np.float32)
            s_by_zone[zk] = _compute_binary_prob_metrics(z_p, z_y)
        if single_site_name is not None and sname == single_site_name:
            s_within_pixel = {zk: dict(within_pixel_out[zk]) for zk in ("C1", "C2", "C1_C2")}
        else:
            s_wp_accs = wp_per_site.get(sname)
            s_within_pixel = {
                zk: (s_wp_accs[zk].finalize() if s_wp_accs is not None else _WithinPixelAcc().finalize())
                for zk in ("C1", "C2", "C1_C2")
            }
        ds_site = donor_per_site.get(sname) or {}
        s_eval = bool(ds_site.get("proxy_evaluable", False)) if ds_site else None
        if s_eval and sp.size > 0:
            eval_only_probs.append(sp)
            eval_only_tgts.append(sy)
        per_site_out[sname] = {
            "overall": s_overall,
            "by_zone": s_by_zone,
            "within_pixel": s_within_pixel,
            "n_s1": ds_site.get("n_s1"),
            "n_matched": ds_site.get("n_matched"),
            "n_unique_donors": ds_site.get("n_unique_donors"),
            "proxy_evaluable": s_eval,
            "rejection_breakdown": ds_site.get("rejection_breakdown"),
        }

    n_matched = int(donor_summary.get("n_matched", 0)) if isinstance(donor_summary, dict) else None
    n_unique_donors = (
        int(donor_summary.get("n_unique_donors", 0)) if isinstance(donor_summary, dict) else None
    )
    proxy_evaluable = (
        bool(donor_summary.get("proxy_evaluable", False)) if isinstance(donor_summary, dict) else None
    )
    all_sites_proxy_evaluable = (
        bool(donor_summary.get("all_sites_proxy_evaluable", False))
        if isinstance(donor_summary, dict)
        else None
    )
    evaluable_sites = (
        list(donor_summary.get("evaluable_sites") or []) if isinstance(donor_summary, dict) else None
    )
    weak_proxy_sites = (
        list(donor_summary.get("weak_proxy_sites") or []) if isinstance(donor_summary, dict) else None
    )
    rejection_breakdown = (
        dict(donor_summary.get("rejection_breakdown") or {})
        if isinstance(donor_summary, dict)
        else None
    )

    p_eo = np.concatenate(eval_only_probs) if eval_only_probs else np.zeros((0,), dtype=np.float32)
    y_eo = np.concatenate(eval_only_tgts) if eval_only_tgts else np.zeros((0,), dtype=np.float32)
    evaluable_sites_only_overall = (
        _compute_binary_prob_metrics(p_eo, y_eo) if isinstance(donor_summary, dict) else None
    )

    return {
        "overall": overall,
        "by_zone": by_zone,
        "within_pixel": within_pixel_out,
        "high_tide_shift_subset": high_tide_shift_subset,
        "per_site": per_site_out,
        "evaluable_sites_only_overall": evaluable_sites_only_overall,
        "pred_prob_std": pred_prob_std,
        "dynamic_collapse_warning": collapse_warn,
        "n_matched": n_matched,
        "n_unique_donors": n_unique_donors,
        "proxy_evaluable": proxy_evaluable,
        "all_sites_proxy_evaluable": all_sites_proxy_evaluable,
        "evaluable_sites": evaluable_sites,
        "weak_proxy_sites": weak_proxy_sites,
        "rejection_breakdown": rejection_breakdown,
        "donor_summary": donor_summary,
    }

class _PairStatsAcc:

    def __init__(self) -> None:
        self.n_px: int = 0
        self.n_viol: int = 0
        self.sum_viol: float = 0.0
        self.sum_dp: float = 0.0

    def update(self, p_low: np.ndarray, p_high: np.ndarray, mask: np.ndarray, eps: float) -> None:
        if not mask.any():
            return
        pl = p_low[mask].astype(np.float64, copy=False)
        ph = p_high[mask].astype(np.float64, copy=False)
        dp = ph - pl
        diff_viol = pl - ph
        viol_m = diff_viol > float(eps)
        self.n_px += int(pl.size)
        self.n_viol += int(np.sum(viol_m))
        self.sum_viol += float(np.sum(np.maximum(0.0, diff_viol - float(eps))))
        self.sum_dp += float(np.sum(dp))

    def finalize(self) -> Dict[str, Any]:
        if self.n_px == 0:
            return {"n_px": 0, "mvr": None, "mean_viol": None, "mean_dp": None}
        return {
            "n_px": int(self.n_px),
            "mvr": float(self.n_viol / self.n_px),
            "mean_viol": float(self.sum_viol / self.n_px),
            "mean_dp": float(self.sum_dp / self.n_px),
        }

class _SweepStatsAcc:

    def __init__(self) -> None:
        self.n_px: int = 0
        self.n_viol_lo_hi: int = 0
        self.n_viol_lo_mid: int = 0
        self.n_viol_mid_hi: int = 0
        self.n_viol_any: int = 0
        self.n_active: int = 0
        self.sum_dp: float = 0.0
        self.sum_dp_lo_mid: float = 0.0
        self.sum_dp_mid_hi: float = 0.0
        self.sum_range: float = 0.0

    def update(
        self,
        p05: np.ndarray,
        p_mid: np.ndarray,
        p95: np.ndarray,
        mask: np.ndarray,
        eps: float,
    ) -> None:
        if not mask.any():
            return
        a05 = p05[mask].astype(np.float64, copy=False)
        amid = p_mid[mask].astype(np.float64, copy=False)
        a95 = p95[mask].astype(np.float64, copy=False)
        eps_f = float(eps)

        v_lo_hi = (a05 - a95) > eps_f
        v_lo_mid = (a05 - amid) > eps_f
        v_mid_hi = (amid - a95) > eps_f
        v_any = v_lo_hi | v_lo_mid | v_mid_hi

        p_max = np.maximum(np.maximum(a05, amid), a95)
        p_min = np.minimum(np.minimum(a05, amid), a95)
        p_range = p_max - p_min

        self.n_px += int(a05.size)
        self.n_viol_lo_hi += int(np.sum(v_lo_hi))
        self.n_viol_lo_mid += int(np.sum(v_lo_mid))
        self.n_viol_mid_hi += int(np.sum(v_mid_hi))
        self.n_viol_any += int(np.sum(v_any))
        self.n_active += int(np.sum(p_range >= 0.05))
        self.sum_dp += float(np.sum(a95 - a05))
        self.sum_dp_lo_mid += float(np.sum(amid - a05))
        self.sum_dp_mid_hi += float(np.sum(a95 - amid))
        self.sum_range += float(np.sum(p_range))

    def finalize(self) -> Dict[str, Any]:
        if self.n_px == 0:
            return {
                "n_px": 0,
                "sweep_mvr_p05_p95": None,
                "sweep_mvr_p05_hmid": None,
                "sweep_mvr_hmid_p95": None,
                "sweep_mvr_any_step": None,
                "sweep_dp_mean": None,
                "sweep_dp_p05_hmid": None,
                "sweep_dp_hmid_p95": None,
                "sweep_range_mean": None,
                "sweep_active_frac": None,
            }
        n = float(self.n_px)
        return {
            "n_px": int(self.n_px),
            "sweep_mvr_p05_p95": float(self.n_viol_lo_hi / n),
            "sweep_mvr_p05_hmid": float(self.n_viol_lo_mid / n),
            "sweep_mvr_hmid_p95": float(self.n_viol_mid_hi / n),
            "sweep_mvr_any_step": float(self.n_viol_any / n),
            "sweep_dp_mean": float(self.sum_dp / n),
            "sweep_dp_p05_hmid": float(self.sum_dp_lo_mid / n),
            "sweep_dp_hmid_p95": float(self.sum_dp_mid_hi / n),
            "sweep_range_mean": float(self.sum_range / n),
            "sweep_active_frac": float(self.n_active / n),
        }

@torch.no_grad()
def evaluate_monotonicity_and_tide_sweep(
    model: nn.Module,
    mono_loader: Any,
    single_loader: Any,
    device: torch.device,
    *,
    tide_stats: Dict[str, float],
    astro_ref_by_site: Dict[str, Dict[str, float]],
    eps: float = 0.01,
    max_sweep_patches_per_site: int = 16,
    amp_enabled: bool = True,
) -> Dict[str, Any]:
    model.eval()

    acc_all = _PairStatsAcc()
    acc_same_phase = _PairStatsAcc()
    acc_by_zone: Dict[str, _PairStatsAcc] = {f"C{c}": _PairStatsAcc() for c in (1, 2, 3)}
    acc_by_dist: Dict[str, _PairStatsAcc] = {
        "0_30m": _PairStatsAcc(),
        "30_60m": _PairStatsAcc(),
        "gt_60m": _PairStatsAcc(),
    }

    if mono_loader is not None:
        for batch in mono_loader:
            if not batch:
                continue
            outputs = _forward_batch(model, batch, device, amp_enabled=amp_enabled)
            probs = torch.sigmoid(outputs["inund_logits"].float()).cpu().numpy()
            p_low = probs[:, 0]
            p_high = probs[:, 1]

            s1_val = batch["s1_valid"].cpu().numpy().astype(bool)
            fv = batch["frame_valid"].cpu().numpy().astype(bool)
            cc = batch["coastal_conn"].cpu().numpy().astype(bool)
            mp_val = batch["mono_pair_valid"].cpu().numpy().astype(bool)
            mp_sp = batch["mono_same_phase"].cpu().numpy().astype(bool)

            base_mask = (
                mp_val[:, None, None]
                & fv[:, 0, None, None]
                & fv[:, 1, None, None]
                & s1_val[:, 0]
                & s1_val[:, 1]
                & cc
            )
            if not base_mask.any():
                continue

            acc_all.update(p_low, p_high, base_mask, eps=eps)
            acc_same_phase.update(p_low, p_high, base_mask & mp_sp[:, None, None], eps=eps)

            z_tgt = batch["zone_target"].cpu().numpy()
            z_val = batch["zone_valid"].cpu().numpy().astype(bool)
            for cid in (1, 2, 3):
                acc_by_zone[f"C{cid}"].update(
                    p_low, p_high, base_mask & z_val & (z_tgt == cid), eps=eps
                )

            dist = batch["dist_to_water_m"].cpu().numpy()
            fin_d = np.isfinite(dist)
            acc_by_dist["0_30m"].update(p_low, p_high, base_mask & fin_d & (dist < 30.0), eps=eps)
            acc_by_dist["30_60m"].update(
                p_low, p_high, base_mask & fin_d & (dist >= 30.0) & (dist < 60.0), eps=eps
            )
            acc_by_dist["gt_60m"].update(p_low, p_high, base_mask & fin_d & (dist >= 60.0), eps=eps)

    sweep_overall = _SweepStatsAcc()
    sweep_by_zone: Dict[str, _SweepStatsAcc] = {f"C{c}": _SweepStatsAcc() for c in (1, 2, 3)}
    sweep_seen_patches: Dict[str, set] = {}
    sweep_scenes_by_site: Dict[str, set] = {}
    n_sweep_patches_total = 0

    target_scene_plan: Dict[Tuple[str, Tuple[int, int]], str] = {}
    ds_single = getattr(single_loader, "dataset", None)
    if (
        ds_single is not None
        and hasattr(ds_single, "_site_handles")
        and hasattr(ds_single, "samples")
        and int(max_sweep_patches_per_site) > 0
    ):
        patches_by_site: Dict[str, List[Tuple[int, int]]] = {}
        for spec in ds_single.samples:
            sname = str(spec["site"])
            pyx = (int(spec["patch_yx"][0]), int(spec["patch_yx"][1]))
            plist = patches_by_site.setdefault(sname, [])
            if pyx not in plist:
                plist.append(pyx)
        for sname, plist in patches_by_site.items():
            hnd = ds_single._site_handles.get(sname)
            if not hnd or not hnd.get("s1_indices"):
                continue
            s1_idx = list(hnd["s1_indices"])
            h_arr = hnd.get("h_cohort_arr", hnd["h_arr"])
            s1_sorted = sorted(
                s1_idx,
                key=lambda idx: (
                    float(h_arr[idx]) if np.isfinite(float(h_arr[idx])) else 0.0,
                    int(idx),
                ),
            )
            scene_names = [str(hnd["scene_ids"][idx]) for idx in s1_sorted]
            n_scenes = len(scene_names)
            n_target = min(len(plist), int(max_sweep_patches_per_site))
            if n_scenes >= n_target and n_target > 1:
                spread_pos = np.round(np.linspace(0, n_scenes - 1, n_target)).astype(int).tolist()
            else:
                spread_pos = [k % n_scenes for k in range(n_target)]
            for k, pyx in enumerate(plist):
                pos = spread_pos[k] if k < n_target else (k % n_scenes)
                target_scene_plan[(sname, pyx)] = scene_names[int(pos)]

    def _run_sweep_for_item(
        sname: str,
        scene_id: str,
        s1_item: torch.Tensor,
        s1_val_item: np.ndarray,
        s1_raw_item: Optional[torch.Tensor],
        s2_ref_item: Optional[Dict[str, torch.Tensor]],
        dh_scene: float,
        eval_m: np.ndarray,
        z_tgt_item: np.ndarray,
        z_val_item: np.ndarray,
    ) -> None:
        nonlocal n_sweep_patches_total
        ref = astro_ref_by_site.get(sname)
        if ref is not None:
            p05_m = float(ref["p05"])
            p95_m = float(ref["p95"])
            h_mid_m = float(ref.get("h_mid", 0.5 * (p05_m + p95_m)))
        else:
            p05_m = float(tide_stats["p05"])
            p95_m = float(tide_stats["p95"])
            h_mid_m = 0.5 * (p05_m + p95_m)

        h_sweep = np.array([p05_m, h_mid_m, p95_m], dtype=np.float64)
        dh_sweep = np.full((3,), float(dh_scene), dtype=np.float64)
        ts_np, _tv_np = encode_tide_state(
            h_sweep,
            dh_sweep,
            h_mean=h_mean,
            h_std=h_std,
            dh_dt_std=dh_dt_std,
            p05=p05_m,
            p95=p95_m,
        )

        s1_rep = s1_item.expand(3, -1, -1, -1, -1).contiguous().to(device=device)
        tide_rep = torch.from_numpy(ts_np).unsqueeze(1).to(device=device)
        fv_rep = torch.ones((3, 1), dtype=torch.bool, device=device)
        tv_rep = torch.ones((3, 1), dtype=torch.bool, device=device)

        sw_kwargs: Dict[str, Any] = {}
        if bool(getattr(model, "accepts_raw_s1_inputs", False)):
            sw_kwargs["s1_valid"] = (
                torch.from_numpy(s1_val_item).unsqueeze(0).unsqueeze(1).expand(3, -1, -1, -1).contiguous().to(device=device)
            )
            if s1_raw_item is not None:
                sw_kwargs["s1_raw_db"] = (
                    s1_raw_item.expand(3, -1, -1, -1, -1).contiguous().to(device=device)
                )
        sw_kwargs.update(_repeat_s2_ref_item(s2_ref_item, 3, device))

        with autocast_context(device, enabled=amp_enabled):
            out_sw = model(s1_rep, tide_rep, frame_valid=fv_rep, tide_valid=tv_rep, **sw_kwargs)
        p_sw = torch.sigmoid(out_sw["inund_logits"].float()).cpu().numpy()[:, 0]

        sweep_overall.update(p_sw[0], p_sw[1], p_sw[2], eval_m, eps=eps)
        for cid in (1, 2, 3):
            zm = eval_m & z_val_item & (z_tgt_item == cid)
            sweep_by_zone[f"C{cid}"].update(p_sw[0], p_sw[1], p_sw[2], zm, eps=eps)
        n_sweep_patches_total += 1
        if scene_id:
            sweep_scenes_by_site.setdefault(sname, set()).add(scene_id)

    if single_loader is not None and int(max_sweep_patches_per_site) > 0:
        h_mean = float(tide_stats["h_mean"])
        h_std = float(tide_stats["h_std"])
        dh_dt_std = float(tide_stats["dh_dt_std"])
        fallback_items: Dict[Tuple[str, Tuple[int, int]], Tuple[Any, ...]] = {}

        for batch in single_loader:
            if not batch:
                continue
            s1_b = batch["s1"]
            s1_raw_b = batch.get("s1_raw_db")
            s1_val_b = batch["s1_valid"].cpu().numpy().astype(bool)
            fv_b = batch["frame_valid"].cpu().numpy().astype(bool)
            cc_b = batch["coastal_conn"].cpu().numpy().astype(bool)
            z_tgt_b = batch["zone_target"].cpu().numpy()
            z_val_b = batch["zone_valid"].cpu().numpy().astype(bool)
            dh_b = batch["dh_dt_mh"].cpu().numpy() if "dh_dt_mh" in batch else None
            metas = batch["meta"]

            for bi in range(s1_b.shape[0]):
                if not bool(fv_b[bi, 0]):
                    continue
                meta = metas[bi]
                sname = str(meta["site"])
                patch_yx = (int(meta["patch_yx"][0]), int(meta["patch_yx"][1]))
                scene_ids_m = meta.get("scene_ids")
                scene_id = str(scene_ids_m[0]) if (scene_ids_m and len(scene_ids_m) > 0) else ""

                seen = sweep_seen_patches.setdefault(sname, set())
                if len(seen) >= int(max_sweep_patches_per_site) or patch_yx in seen:
                    continue

                eval_m = s1_val_b[bi, 0] & cc_b[bi]
                plan_key = (sname, patch_yx)
                if not eval_m.any():
                    if target_scene_plan.get(plan_key) == scene_id:
                        target_scene_plan.pop(plan_key, None)
                    continue

                dh_scene = 0.0
                if dh_b is not None:
                    dv = float(dh_b[bi, 0])
                    if np.isfinite(dv):
                        dh_scene = dv

                s1_raw_item = s1_raw_b[bi : bi + 1, :1] if s1_raw_b is not None else None
                s2_ref_item = _slice_s2_ref_item(model, batch, bi, clone=False)

                if target_scene_plan:
                    planned = target_scene_plan.get(plan_key)
                    if planned is not None and scene_id != planned:
                        if plan_key not in fallback_items:
                            fallback_items[plan_key] = (
                                sname,
                                scene_id,
                                s1_b[bi : bi + 1, :1].clone(),
                                s1_val_b[bi, 0].copy(),
                                s1_raw_item.clone() if s1_raw_item is not None else None,
                                _slice_s2_ref_item(model, batch, bi, clone=True),
                                dh_scene,
                                eval_m.copy(),
                                z_tgt_b[bi].copy(),
                                z_val_b[bi].copy(),
                            )
                        continue
                else:
                    used_scenes = sweep_scenes_by_site.setdefault(sname, set())
                    if scene_id and scene_id in used_scenes:
                        if plan_key not in fallback_items:
                            fallback_items[plan_key] = (
                                sname,
                                scene_id,
                                s1_b[bi : bi + 1, :1].clone(),
                                s1_val_b[bi, 0].copy(),
                                s1_raw_item.clone() if s1_raw_item is not None else None,
                                _slice_s2_ref_item(model, batch, bi, clone=True),
                                dh_scene,
                                eval_m.copy(),
                                z_tgt_b[bi].copy(),
                                z_val_b[bi].copy(),
                            )
                        continue

                seen.add(patch_yx)
                fallback_items.pop(plan_key, None)
                _run_sweep_for_item(
                    sname,
                    scene_id,
                    s1_b[bi : bi + 1, :1],
                    s1_val_b[bi, 0],
                    s1_raw_item,
                    s2_ref_item,
                    dh_scene,
                    eval_m,
                    z_tgt_b[bi],
                    z_val_b[bi],
                )

        for (sname, patch_yx), payload in fallback_items.items():
            seen = sweep_seen_patches.setdefault(sname, set())
            if len(seen) >= int(max_sweep_patches_per_site) or patch_yx in seen:
                continue
            seen.add(patch_yx)
            _run_sweep_for_item(*payload)

    sweep_res = sweep_overall.finalize()
    dp_mean = sweep_res["sweep_dp_mean"]
    range_mean = sweep_res["sweep_range_mean"]
    const_warn = bool(range_mean is None or float(range_mean) < 0.01)
    per_site_unique_scenes = {s: len(v) for s, v in sweep_scenes_by_site.items()}
    n_unique_sweep_scenes = int(sum(per_site_unique_scenes.values()))

    return {
        "eps": float(eps),
        "real_pairs": {
            "all": acc_all.finalize(),
            "same_phase": acc_same_phase.finalize(),
            "by_zone": {k: v.finalize() for k, v in acc_by_zone.items()},
            "by_dist_to_water_m": {k: v.finalize() for k, v in acc_by_dist.items()},
        },
        "tide_sweep": {
            "n_patches": int(n_sweep_patches_total),
            "n_unique_sweep_scenes": n_unique_sweep_scenes,
            "per_site_unique_sweep_scenes": per_site_unique_scenes,
            "sweep_scene_ids_by_site": {s: sorted(v) for s, v in sweep_scenes_by_site.items()},
            "sweep_levels_desc": "astro_p05, h_mid=(p05+p95)/2, astro_p95",
            "sweep_phase_mode": "preserve_scene_dh_dt",
            "overall": sweep_res,
            "by_zone": {k: v.finalize() for k, v in sweep_by_zone.items()},
            "sweep_mvr_p05_p95": sweep_res["sweep_mvr_p05_p95"],
            "sweep_mvr_any_step": sweep_res["sweep_mvr_any_step"],
            "sweep_dp_mean": dp_mean,
            "sweep_range_mean": range_mean,
            "sweep_active_frac": sweep_res["sweep_active_frac"],
            "constant_tide_response_warning": const_warn,
        },
    }

def compute_supported_tide_interval(
    h_acq: float,
    dh_acq: float,
    astro_p05: float,
    astro_p95: float,
    site_tide_support: Sequence[Tuple[float, float]],
    *,
    min_span_m: float = 0.30,
    max_h_shift_m: float = 0.50,
    max_dh_dt_diff_mh: float = 0.15,
    slack_dh_dt_mh: float = 0.08,
) -> Optional[Tuple[float, float]]:
    if not (
        math.isfinite(h_acq)
        and math.isfinite(dh_acq)
        and math.isfinite(astro_p05)
        and math.isfinite(astro_p95)
    ):
        return None
    if not site_tide_support:
        return None

    matched_h: List[float] = []
    dh_tol = float(max_dh_dt_diff_mh)
    for h_s, dh_s in site_tide_support:
        hs_f = float(h_s)
        dhs_f = float(dh_s)
        if not (math.isfinite(hs_f) and math.isfinite(dhs_f)):
            continue
        if abs(dhs_f - float(dh_acq)) > dh_tol:
            continue
        if not is_same_phase_or_both_slack(dhs_f, float(dh_acq), slack_dh_dt_mh=slack_dh_dt_mh):
            continue
        matched_h.append(hs_f)

    if not matched_h:
        return None

    train_lo = min(matched_h)
    train_hi = max(matched_h)
    lo_bound = max(float(astro_p05), float(h_acq) - float(max_h_shift_m), train_lo)
    hi_bound = min(float(astro_p95), float(h_acq) + float(max_h_shift_m), train_hi)
    if (hi_bound - lo_bound) < float(min_span_m):
        return None
    return float(lo_bound), float(hi_bound)

@torch.no_grad()
def evaluate_val_supported_tide_guard(
    model: nn.Module,
    val_single_loader: Any,
    device: torch.device,
    *,
    tide_stats: Dict[str, float],
    astro_ref_by_site: Dict[str, Dict[str, float]],
    tide_support_by_site: Dict[str, Sequence[Tuple[float, float]]],
    eps: float = 0.01,
    max_patches_per_site: int = 16,
    max_mvr: float = 0.05,
    amp_enabled: bool = True,
    min_span_m: float = 0.30,
    max_h_shift_m: float = 0.50,
    max_dh_dt_diff_mh: float = 0.15,
    slack_dh_dt_mh: float = 0.08,
) -> Dict[str, Any]:
    model.eval()
    acc_c1_c2 = _SweepStatsAcc()

    n_supported_scenes = 0
    n_skipped_unsupported = 0
    has_nonfinite_preds = False
    n_nonfinite_pred_px = 0
    seen_patches_by_site: Dict[str, set] = {}
    used_scenes_by_site: Dict[str, set] = {}
    fallback_candidates: Dict[Tuple[str, Tuple[int, int]], Tuple[Any, ...]] = {}

    h_mean = float(tide_stats["h_mean"])
    h_std = float(tide_stats["h_std"])
    dh_dt_std = float(tide_stats["dh_dt_std"])

    def _eval_supported_item(
        sname: str,
        scene_id: str,
        s1_item: torch.Tensor,
        s1_val_item: np.ndarray,
        s1_raw_item: Optional[torch.Tensor],
        s2_ref_item: Optional[Dict[str, torch.Tensor]],
        dh_acq: float,
        p05_m: float,
        p95_m: float,
        lo_bound: float,
        hi_bound: float,
        trans_m: np.ndarray,
    ) -> None:
        nonlocal n_supported_scenes, has_nonfinite_preds, n_nonfinite_pred_px
        h_mid_sup = 0.5 * (lo_bound + hi_bound)
        h_sweep = np.array([lo_bound, h_mid_sup, hi_bound], dtype=np.float64)
        dh_sweep = np.full((3,), float(dh_acq), dtype=np.float64)
        ts_np, _tv_np = encode_tide_state(
            h_sweep,
            dh_sweep,
            h_mean=h_mean,
            h_std=h_std,
            dh_dt_std=dh_dt_std,
            p05=p05_m,
            p95=p95_m,
        )

        s1_rep = s1_item.expand(3, -1, -1, -1, -1).contiguous().to(device=device)
        tide_rep = torch.from_numpy(ts_np).unsqueeze(1).to(device=device)
        fv_rep = torch.ones((3, 1), dtype=torch.bool, device=device)
        tv_rep = torch.ones((3, 1), dtype=torch.bool, device=device)
        s2_rep_kwargs = _repeat_s2_ref_item(s2_ref_item, 3, device)

        with autocast_context(device, enabled=amp_enabled):
            if hasattr(model, "forward_inund_only") and (
                not bool(getattr(model, "accepts_raw_s1_inputs", False))
            ):
                inund_logits = model.forward_inund_only(
                    s1_rep, tide_rep, frame_valid=fv_rep, tide_valid=tv_rep, **s2_rep_kwargs
                )
            else:
                sw_kwargs: Dict[str, Any] = dict(s2_rep_kwargs)
                if bool(getattr(model, "accepts_raw_s1_inputs", False)):
                    sw_kwargs["s1_valid"] = (
                        torch.from_numpy(s1_val_item)
                        .unsqueeze(0)
                        .unsqueeze(1)
                        .expand(3, -1, -1, -1)
                        .contiguous()
                        .to(device=device)
                    )
                    if s1_raw_item is not None:
                        sw_kwargs["s1_raw_db"] = (
                            s1_raw_item.expand(3, -1, -1, -1, -1).contiguous().to(device=device)
                        )
                inund_logits = model(
                    s1_rep, tide_rep, frame_valid=fv_rep, tide_valid=tv_rep, **sw_kwargs
                )["inund_logits"]

        logits_np = inund_logits.float().cpu().numpy()[:, 0]
        nonfin_m = (~np.all(np.isfinite(logits_np), axis=0)) & trans_m
        n_nf = int(nonfin_m.sum())
        if n_nf > 0:
            has_nonfinite_preds = True
            n_nonfinite_pred_px += n_nf
        else:
            p_sw = torch.sigmoid(inund_logits.float()).cpu().numpy()[:, 0]
            if not np.all(np.isfinite(p_sw[:, trans_m])):
                has_nonfinite_preds = True
                n_nonfinite_pred_px += int(trans_m.sum())
            else:
                acc_c1_c2.update(p_sw[0], p_sw[1], p_sw[2], trans_m, eps=eps)
        n_supported_scenes += 1
        if scene_id:
            used_scenes_by_site.setdefault(sname, set()).add(scene_id)

    if val_single_loader is not None and int(max_patches_per_site) > 0:
        for batch in val_single_loader:
            if not batch:
                continue
            s1_b = batch["s1"]
            s1_raw_b = batch.get("s1_raw_db")
            s1_val_b = batch["s1_valid"].cpu().numpy().astype(bool)
            fv_b = batch["frame_valid"].cpu().numpy().astype(bool)
            tv_b = (
                batch["tide_valid"].cpu().numpy().astype(bool)
                if "tide_valid" in batch
                else fv_b
            )
            h_b = batch["h_eff_m"].cpu().numpy() if "h_eff_m" in batch else None
            dh_b = batch["dh_dt_mh"].cpu().numpy() if "dh_dt_mh" in batch else None
            p05_b = batch["astro_p05_m"].cpu().numpy() if "astro_p05_m" in batch else None
            p95_b = batch["astro_p95_m"].cpu().numpy() if "astro_p95_m" in batch else None
            cc_b = batch["coastal_conn"].cpu().numpy().astype(bool)
            z_tgt_b = batch["zone_target"].cpu().numpy()
            z_val_b = batch["zone_valid"].cpu().numpy().astype(bool)
            metas = batch["meta"]

            for bi in range(s1_b.shape[0]):
                if not (bool(fv_b[bi, 0]) and bool(tv_b[bi, 0])):
                    continue
                meta = metas[bi]
                sname = str(meta["site"])
                patch_yx = (int(meta["patch_yx"][0]), int(meta["patch_yx"][1]))
                scene_ids_m = meta.get("scene_ids")
                scene_id = str(scene_ids_m[0]) if (scene_ids_m and len(scene_ids_m) > 0) else ""

                seen = seen_patches_by_site.setdefault(sname, set())
                if len(seen) >= int(max_patches_per_site) or patch_yx in seen:
                    continue

                trans_m = (
                    s1_val_b[bi, 0]
                    & cc_b[bi]
                    & z_val_b[bi]
                    & ((z_tgt_b[bi] == 1) | (z_tgt_b[bi] == 2))
                )
                if not trans_m.any():
                    continue

                h_acq = float(h_b[bi, 0]) if h_b is not None else float("nan")
                dh_acq = float(dh_b[bi, 0]) if dh_b is not None else float("nan")

                ref = astro_ref_by_site.get(sname)
                if ref is not None:
                    p05_m = float(ref["p05"])
                    p95_m = float(ref["p95"])
                elif p05_b is not None and p95_b is not None:
                    p05_m = float(p05_b[bi])
                    p95_m = float(p95_b[bi])
                else:
                    p05_m = float(tide_stats["p05"])
                    p95_m = float(tide_stats["p95"])

                interval = compute_supported_tide_interval(
                    h_acq,
                    dh_acq,
                    p05_m,
                    p95_m,
                    tide_support_by_site.get(sname, ()),
                    min_span_m=min_span_m,
                    max_h_shift_m=max_h_shift_m,
                    max_dh_dt_diff_mh=max_dh_dt_diff_mh,
                    slack_dh_dt_mh=slack_dh_dt_mh,
                )
                if interval is None:
                    n_skipped_unsupported += 1
                    continue

                lo_bound, hi_bound = interval
                s1_raw_item = s1_raw_b[bi : bi + 1, :1] if s1_raw_b is not None else None
                s2_ref_item = _slice_s2_ref_item(model, batch, bi, clone=False)
                plan_key = (sname, patch_yx)

                used_scenes = used_scenes_by_site.setdefault(sname, set())
                if scene_id and scene_id in used_scenes:
                    if plan_key not in fallback_candidates:
                        fallback_candidates[plan_key] = (
                            sname,
                            scene_id,
                            s1_b[bi : bi + 1, :1].clone(),
                            s1_val_b[bi, 0].copy(),
                            s1_raw_item.clone() if s1_raw_item is not None else None,
                            _slice_s2_ref_item(model, batch, bi, clone=True),
                            dh_acq,
                            p05_m,
                            p95_m,
                            lo_bound,
                            hi_bound,
                            trans_m.copy(),
                        )
                    continue

                seen.add(patch_yx)
                fallback_candidates.pop(plan_key, None)
                _eval_supported_item(
                    sname,
                    scene_id,
                    s1_b[bi : bi + 1, :1],
                    s1_val_b[bi, 0],
                    s1_raw_item,
                    s2_ref_item,
                    dh_acq,
                    p05_m,
                    p95_m,
                    lo_bound,
                    hi_bound,
                    trans_m,
                )

        for (sname, patch_yx), payload in fallback_candidates.items():
            seen = seen_patches_by_site.setdefault(sname, set())
            if len(seen) >= int(max_patches_per_site) or patch_yx in seen:
                continue
            seen.add(patch_yx)
            _eval_supported_item(*payload)

    guard_mask_mode = "transition_c1_c2"
    if has_nonfinite_preds:
        sweep_res = {
            "n_px": 0,
            "sweep_mvr_p05_p95": None,
            "sweep_mvr_any_step": None,
            "sweep_dp_mean": None,
            "sweep_range_mean": None,
            "sweep_active_frac": None,
        }
        guard_reason = "nonfinite_predictions"
    elif acc_c1_c2.n_px == 0:
        sweep_res = acc_c1_c2.finalize()
        guard_reason = "no_supported_c1_c2_pixels"
    else:
        sweep_res = acc_c1_c2.finalize()
        guard_reason = "evaluated"

    range_mean = sweep_res["sweep_range_mean"]
    mvr_any = sweep_res["sweep_mvr_any_step"]
    range_ok = (range_mean is not None) and math.isfinite(float(range_mean))
    mvr_ok = (mvr_any is not None) and math.isfinite(float(mvr_any))
    const_warn = bool((not range_ok) or float(range_mean) < 0.01)
    passed = bool(
        (not has_nonfinite_preds)
        and (acc_c1_c2.n_px > 0)
        and (not const_warn)
        and mvr_ok
        and (float(mvr_any) <= float(max_mvr))
    )

    return {
        "guard_mask_mode": guard_mask_mode,
        "guard_reason": guard_reason,
        "has_nonfinite_preds": bool(has_nonfinite_preds),
        "n_nonfinite_pred_px": int(n_nonfinite_pred_px),
        "n_px": int(sweep_res["n_px"]),
        "n_supported_scenes": int(n_supported_scenes),
        "n_skipped_unsupported": int(n_skipped_unsupported),
        "sweep_mvr_any_step": mvr_any,
        "sweep_mvr_p05_p95": sweep_res["sweep_mvr_p05_p95"],
        "sweep_dp_mean": sweep_res["sweep_dp_mean"],
        "sweep_range_mean": range_mean,
        "sweep_active_frac": sweep_res["sweep_active_frac"],
        "constant_tide_response_warning": const_warn,
        "max_mvr": float(max_mvr),
        "passed": passed,
    }

class _CausalTideInterventionLoader:

    def __init__(
        self,
        base_loader: Any,
        *,
        mode: str,
        tide_stats: Dict[str, float],
        astro_ref_by_site: Dict[str, Dict[str, float]],
        reversed_scene_map: Optional[Dict[str, Dict[str, Tuple[float, float]]]] = None,
    ) -> None:
        self.base_loader = base_loader
        self.dataset = getattr(base_loader, "dataset", None)
        self.mode = str(mode)
        self.tide_stats = tide_stats
        self.astro_ref_by_site = astro_ref_by_site
        self.reversed_scene_map = reversed_scene_map or {}

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        h_mean = float(self.tide_stats["h_mean"])
        h_std = float(self.tide_stats["h_std"])
        dh_dt_std = float(self.tide_stats["dh_dt_std"])
        default_p05 = float(self.tide_stats["p05"])
        default_p95 = float(self.tide_stats["p95"])

        for batch in self.base_loader:
            if not batch:
                yield batch
                continue
            tide_orig = batch["tide_state"]
            b_sz, t_sz = int(tide_orig.shape[0]), int(tide_orig.shape[1])
            fv_np = batch["frame_valid"].cpu().numpy().astype(bool)
            tv_np = (
                batch["tide_valid"].cpu().numpy().astype(bool) & fv_np
                if "tide_valid" in batch
                else fv_np
            )
            h_orig_np = batch["h_eff_m"].cpu().numpy() if "h_eff_m" in batch else None
            dh_orig_np = batch["dh_dt_mh"].cpu().numpy() if "dh_dt_mh" in batch else None
            p05_b = batch["astro_p05_m"].cpu().numpy() if "astro_p05_m" in batch else None
            p95_b = batch["astro_p95_m"].cpu().numpy() if "astro_p95_m" in batch else None
            metas = batch.get("meta")

            new_tide_np = np.zeros((b_sz, t_sz, int(tide_orig.shape[-1])), dtype=np.float32)

            for bi in range(b_sz):
                meta = metas[bi] if (metas is not None and bi < len(metas)) else {}
                sname = str(meta["site"]) if "site" in meta else "default"
                scene_ids_m = meta.get("scene_ids") or []
                ref = self.astro_ref_by_site.get(sname)
                if ref is not None:
                    p05_m = float(ref["p05"])
                    p95_m = float(ref["p95"])
                elif p05_b is not None and p95_b is not None:
                    p05_m = float(p05_b[bi])
                    p95_m = float(p95_b[bi])
                else:
                    p05_m = default_p05
                    p95_m = default_p95
                h_mid_m = 0.5 * (p05_m + p95_m)

                site_rev = self.reversed_scene_map.get(sname) or {}
                h_in = np.full((t_sz,), np.nan, dtype=np.float64)
                dh_in = np.full((t_sz,), np.nan, dtype=np.float64)

                for ti in range(t_sz):
                    if not bool(tv_np[bi, ti]):
                        continue
                    if self.mode == "const_mid":
                        h_in[ti] = h_mid_m
                        dh_in[ti] = 0.0
                    elif self.mode == "reversed":
                        sc_id = str(scene_ids_m[ti]) if ti < len(scene_ids_m) else ""
                        if sc_id in site_rev:
                            h_in[ti], dh_in[ti] = site_rev[sc_id]
                        elif h_orig_np is not None and dh_orig_np is not None:
                            h_in[ti] = float(h_orig_np[bi, ti])
                            dh_in[ti] = float(dh_orig_np[bi, ti])
                    else:
                        raise ValueError(f"Unsupported causal intervention mode={self.mode!r}")

                ts_b, tv_enc = encode_tide_state(
                    h_in,
                    dh_in,
                    h_mean=h_mean,
                    h_std=h_std,
                    dh_dt_std=dh_dt_std,
                    p05=p05_m,
                    p95=p95_m,
                )
                eff_v = tv_np[bi] & tv_enc
                new_tide_np[bi] = np.where(eff_v[:, None], ts_b, np.float32(0.0))

            batch_mod = dict(batch)
            batch_mod["tide_state"] = torch.from_numpy(new_tide_np).to(dtype=tide_orig.dtype)
            yield batch_mod

def _build_reversed_tide_map(
    single_loader: Any,
) -> Tuple[Dict[str, Dict[str, Tuple[float, float]]], Dict[str, int]]:
    scenes_by_site: Dict[str, Dict[str, Tuple[float, float]]] = {}
    ds = getattr(single_loader, "dataset", None)
    if ds is not None and hasattr(ds, "_site_handles"):
        for sname, hnd in ds._site_handles.items():
            h_arr = hnd["h_arr"]
            dh_arr = hnd["dh_arr"]
            scene_ids = hnd["scene_ids"]
            donor_by_s1 = hnd.get("donor_by_s1_idx") or {}
            s_map: Dict[str, Tuple[float, float]] = {}
            for t_idx in hnd["s1_indices"]:
                drec = donor_by_s1.get(int(t_idx))
                if not (drec is not None and drec.get("matched") and int(drec.get("donor_s2_zarr_idx", -1)) >= 0):
                    continue
                hv = float(h_arr[int(t_idx)])
                dhv = float(dh_arr[int(t_idx)])
                if math.isfinite(hv) and math.isfinite(dhv):
                    s_map[str(scene_ids[int(t_idx)])] = (hv, dhv)
            scenes_by_site[str(sname)] = s_map
    else:
        for batch in single_loader:
            if not batch:
                continue
            fv_np = batch["frame_valid"].cpu().numpy().astype(bool)
            tv_np = (
                batch["tide_valid"].cpu().numpy().astype(bool) & fv_np
                if "tide_valid" in batch
                else fv_np
            )
            iv_np = batch["inund_valid"].cpu().numpy().astype(bool)
            h_np = batch["h_eff_m"].cpu().numpy() if "h_eff_m" in batch else None
            dh_np = batch["dh_dt_mh"].cpu().numpy() if "dh_dt_mh" in batch else None
            metas = batch.get("meta")
            if h_np is None or dh_np is None:
                continue
            for bi in range(fv_np.shape[0]):
                meta = metas[bi] if (metas is not None and bi < len(metas)) else {}
                sname = str(meta["site"]) if "site" in meta else "default"
                sc_ids = meta.get("scene_ids") or []
                s_map = scenes_by_site.setdefault(sname, {})
                for ti in range(fv_np.shape[1]):
                    if not (bool(tv_np[bi, ti]) and bool(iv_np[bi, ti].any())):
                        continue
                    hv = float(h_np[bi, ti])
                    dhv = float(dh_np[bi, ti])
                    sc_id = str(sc_ids[ti]) if ti < len(sc_ids) else f"f{ti}"
                    if math.isfinite(hv) and math.isfinite(dhv) and sc_id not in s_map:
                        s_map[sc_id] = (hv, dhv)

    reversed_map: Dict[str, Dict[str, Tuple[float, float]]] = {}
    n_scenes_by_site: Dict[str, int] = {}
    for sname, s_map in scenes_by_site.items():
        ordered = sorted(s_map.items(), key=lambda kv: (kv[1][0], kv[0]))
        n_sc = len(ordered)
        n_scenes_by_site[sname] = int(n_sc)
        rev_s: Dict[str, Tuple[float, float]] = {}
        for k, (sc_id, _vals) in enumerate(ordered):
            rev_s[sc_id] = ordered[n_sc - 1 - k][1]
        reversed_map[sname] = rev_s
    return reversed_map, n_scenes_by_site

@torch.no_grad()
def evaluate_causal_tide_interventions(
    model: nn.Module,
    single_loader: Any,
    device: torch.device,
    *,
    tide_stats: Optional[Dict[str, float]] = None,
    astro_ref_by_site: Optional[Dict[str, Dict[str, float]]] = None,
    donor_summary: Optional[Dict[str, Any]] = None,
    amp_enabled: bool = True,
) -> Dict[str, Any]:
    model.eval()
    ds = getattr(single_loader, "dataset", None)
    if tide_stats is None:
        if ds is not None and hasattr(ds, "tide_stats"):
            tide_stats = ds.tide_stats
        else:
            raise ValueError("`tide_stats` must be provided when loader.dataset lacks `tide_stats`.")
    if astro_ref_by_site is None:
        if ds is not None and hasattr(ds, "get_astro_ref_by_site"):
            astro_ref_by_site = ds.get_astro_ref_by_site()
        else:
            astro_ref_by_site = {}
    if donor_summary is None and ds is not None and hasattr(ds, "get_donor_summary"):
        donor_summary = ds.get_donor_summary()

    reversed_scene_map, n_matched_scenes_by_site = _build_reversed_tide_map(single_loader)

    const_loader = _CausalTideInterventionLoader(
        single_loader,
        mode="const_mid",
        tide_stats=tide_stats,
        astro_ref_by_site=astro_ref_by_site,
    )
    rev_loader = _CausalTideInterventionLoader(
        single_loader,
        mode="reversed",
        tide_stats=tide_stats,
        astro_ref_by_site=astro_ref_by_site,
        reversed_scene_map=reversed_scene_map,
    )

    res_const = evaluate_dynamic_inundation(
        model,
        const_loader,
        device,
        donor_summary=donor_summary,
        amp_enabled=amp_enabled,
    )
    res_rev = evaluate_dynamic_inundation(
        model,
        rev_loader,
        device,
        donor_summary=donor_summary,
        amp_enabled=amp_enabled,
    )

    const_mid_h_by_site = {
        sname: float(0.5 * (float(ref["p05"]) + float(ref["p95"])))
        for sname, ref in astro_ref_by_site.items()
    }
    return {
        "const_mid": res_const,
        "reversed": res_rev,
        "intervention_meta": {
            "const_mid_h_by_site": const_mid_h_by_site,
            "reversed_n_matched_scenes_by_site": n_matched_scenes_by_site,
            "s2_ref_and_masks_preserved": True,
        },
    }
