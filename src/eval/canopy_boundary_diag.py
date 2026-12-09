"""Stratified C-band SAR canopy attenuation and observability boundary diagnostics."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import torch
import torch.nn as nn
import numpy as np
from scipy import stats as scipy_stats
import yaml
import zarr

from src.data.dataset import TidalInundationDataset, create_tidal_dataloader
from src.data.labels import (
    IGNORE_INDEX,
    S1_NODATA_INT16,
    decode_s1_db_and_valid,
    encode_tide_state,
)
from src.device import autocast_context, empty_device_cache, resolve_device
from src.eval.evaluator import (
    _PairStatsAcc,
    _SweepStatsAcc,
    _WithinPixelAcc,
    _compute_binary_prob_metrics,
    _compute_regression_metrics,
    _forward_batch,
    _repeat_s2_ref_item,
    _slice_s2_ref_item,
)
from src.models.baselines import (
    NON_DEEP_BASELINE_NAMES,
    SMPBaseline,
    SegFormerBaseline,
    S2RefOnlyUNetBaseline,
    SARLinearBaseline,
    SARZeroParamRule,
    TideOnlyLogisticBaseline,
    build_model,
)
from src.models.tdt_net import SAROnlyTDTNet, UnifiedTDTNet

DIAG_SCHEMA_VERSION = "tdt_canopy_diag_v1"
MJD_2023_START = 59945.0
RADAR_SLOPE_MIN_FRAMES = 10
TIME_INDEP_RADAR_AXES: Tuple[str, ...] = ("radar_vh_indep_fixed", "radar_vh_indep_quartile")
SCIENTIFIC_FRAMING = (
    "Canopy-stratified model response and optical-proxy skill diagnostic. "
    "Optical water proxies cannot directly observe sub-canopy flooding under dense closed "
    "mangrove canopies; zero-positive strata (e.g., C3) are explicitly marked indeterminate "
    "rather than interpreted as physical under-canopy water detection."
)

MIN_UNIQUE_PX_DEFAULT = 500
VALID_DIAG_SPLITS: Tuple[str, ...] = ("test_spatial", "test_double", "loso_test", "val")

HYDRO_ZONE_BINS: Tuple[Tuple[str, int], ...] = (
    ("C1", 1),
    ("C2", 2),
    ("C3", 3),
)

OPTICAL_NDVI_FIXED_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("lt_0.45", -math.inf, 0.45),
    ("0.45_0.65", 0.45, 0.65),
    ("0.65_0.75", 0.65, 0.75),
    ("ge_0.75", 0.75, math.inf),
)

RADAR_VH_FIXED_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("lt_-16.5", -math.inf, -16.5),
    ("-16.5_-15.5", -16.5, -15.5),
    ("-15.5_-14.5", -15.5, -14.5),
    ("ge_-14.5", -14.5, math.inf),
)

DIST_TO_WATER_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("0_30m", 0.0, 30.0),
    ("30_60m", 30.0, 60.0),
    ("60_120m", 60.0, 120.0),
    ("gt_120m", 120.0, math.inf),
)

QUARTILE_LABELS: Tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")

SITE_SCOPE_LABELS: Tuple[str, ...] = (
    "coastal_all",
    "C1",
    "C2",
    "C3",
    "mangrove_C2_C3",
)

_UNEXPECTED_KWARG_RE = re.compile(r"unexpected keyword argument ['\"]([^'\"]+)['\"]")

def _sanitize_json_value(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj

def _mjd_to_doy(mjd: np.ndarray) -> np.ndarray:
    mjd_f = np.asarray(mjd, dtype=np.float64)
    epoch = datetime(1858, 11, 17)
    out = np.empty_like(mjd_f, dtype=np.float64)
    for i, val in enumerate(mjd_f.tolist()):
        if not math.isfinite(val):
            out[i] = math.nan
            continue
        dt = epoch + timedelta(days=float(val))
        jan1 = datetime(dt.year, 1, 1)
        out[i] = (dt - jan1).total_seconds() / 86400.0 + 1.0
    return out

def _deseasonalize_series(
    mjd_vals: Sequence[float],
    h_vals: Sequence[float],
    vv_vals: Sequence[float],
    vh_vals: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    m_arr = np.asarray(mjd_vals, dtype=np.float64)
    h_arr = np.asarray(h_vals, dtype=np.float64)
    vv_arr = np.asarray(vv_vals, dtype=np.float64)
    vh_arr = np.asarray(vh_vals, dtype=np.float64)
    fin = np.isfinite(m_arr) & np.isfinite(h_arr) & np.isfinite(vv_arr) & np.isfinite(vh_arr)
    m_v = m_arr[fin]
    h_v = h_arr[fin]
    vv_v = vv_arr[fin]
    vh_v = vh_arr[fin]
    n = int(m_v.size)
    if n == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return empty, empty, empty, 0, 0

    doy = _mjd_to_doy(m_v)
    ang1 = 2.0 * math.pi * doy / 365.25
    ang2 = 4.0 * math.pi * doy / 365.25
    x_mat = np.column_stack(
        [
            np.ones((n,), dtype=np.float64),
            np.sin(ang1),
            np.cos(ang1),
            np.sin(ang2),
            np.cos(ang2),
        ]
    )
    rank_x = int(np.linalg.matrix_rank(x_mat))
    beta_h, *_ = np.linalg.lstsq(x_mat, h_v, rcond=None)
    beta_vv, *_ = np.linalg.lstsq(x_mat, vv_v, rcond=None)
    beta_vh, *_ = np.linalg.lstsq(x_mat, vh_v, rcond=None)
    r_h = h_v - x_mat @ beta_h
    r_vv = vv_v - x_mat @ beta_vv
    r_vh = vh_v - x_mat @ beta_vh
    return r_h, r_vv, r_vh, n, rank_x

def _partial_slope_from_residuals(
    r_h: np.ndarray,
    r_vv: np.ndarray,
    r_vh: np.ndarray,
    *,
    n_frames: int,
    df: int,
    min_frames: int = RADAR_SLOPE_MIN_FRAMES,
) -> Dict[str, Any]:
    empty_res = {
        "status": "insufficient_frames",
        "n_frames": int(n_frames),
        "df": int(df) if df > 0 else 0,
        "vv_slope_db_per_m": None,
        "vv_p_value": None,
        "vv_r_partial": None,
        "vh_slope_db_per_m": None,
        "vh_p_value": None,
        "vh_r_partial": None,
    }
    if int(n_frames) < int(min_frames) or int(df) <= 0:
        return empty_res

    sxx = float(np.sum(r_h * r_h))
    if (not math.isfinite(sxx)) or sxx <= 1e-12:
        out = dict(empty_res)
        out["status"] = "degenerate_tide_variance"
        return out

    def _fit_one(r_y: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        sxy = float(np.sum(r_h * r_y))
        syy = float(np.sum(r_y * r_y))
        slope = sxy / sxx
        if not math.isfinite(slope):
            return None, None, None
        resid = r_y - slope * r_h
        sse = float(np.sum(resid * resid))
        se = math.sqrt(max(sse / float(df), 0.0) / sxx)
        if se <= 1e-15:
            p_val = 0.0 if abs(slope) > 1e-15 else 1.0
        else:
            t_stat = slope / se
            p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df))
        if not math.isfinite(p_val):
            p_val = None
        r_part: Optional[float] = None
        if syy > 1e-12:
            rv = sxy / math.sqrt(sxx * syy)
            r_part = float(np.clip(rv, -1.0, 1.0)) if math.isfinite(rv) else None
        return float(slope), p_val, r_part

    vv_slope, vv_p, vv_r = _fit_one(r_vv)
    vh_slope, vh_p, vh_r = _fit_one(r_vh)
    return {
        "status": "ok",
        "n_frames": int(n_frames),
        "df": int(df),
        "vv_slope_db_per_m": vv_slope,
        "vv_p_value": vv_p,
        "vv_r_partial": vv_r,
        "vh_slope_db_per_m": vh_slope,
        "vh_p_value": vh_p,
        "vh_r_partial": vh_r,
    }

def compute_deseasonalized_radar_tide_slope(
    mjd_vals: Sequence[float],
    h_vals: Sequence[float],
    vv_vals: Sequence[float],
    vh_vals: Sequence[float],
    *,
    min_frames: int = RADAR_SLOPE_MIN_FRAMES,
) -> Dict[str, Any]:
    r_h, r_vv, r_vh, n, rank_x = _deseasonalize_series(mjd_vals, h_vals, vv_vals, vh_vals)
    df = int(n - rank_x - 1)
    return _partial_slope_from_residuals(
        r_h, r_vv, r_vh, n_frames=n, df=df, min_frames=min_frames
    )

def _deserialize_stats(raw_stats: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw_stats, dict):
        raise ValueError("Checkpoint `stats` must be a dict.")
    out: Dict[str, Any] = {}
    for k, v in raw_stats.items():
        if k in ("s1_mean", "s1_std", "s2_mean", "s2_std", "s2_refl_mean", "s2_refl_std"):
            out[k] = np.asarray(v, dtype=np.float32)
        elif k in ("s1_sum", "s1_sum_sq", "s2_sum", "s2_sum_sq", "s2_refl_sum", "s2_refl_sum_sq"):
            out[k] = np.asarray(v, dtype=np.float64)
        elif k in ("s1_count", "s2_count", "s2_refl_count"):
            out[k] = np.asarray(v, dtype=np.int64)
        elif k in ("effective", "offshore") and isinstance(v, dict):
            out[k] = {str(tk): float(tv) for tk, tv in v.items()}
        elif k == "sites" and isinstance(v, (list, tuple)):
            out[k] = [str(s) for s in v]
        else:
            out[k] = v
    return out

def _accepted_init_params(cls: Any) -> Optional[set]:
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return None
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return {name for name in params if name != "self"}

def _build_deep_model_safely(
    model_name: str,
    model_cfg: Dict[str, Any],
    state_dict: Dict[str, Any],
    config_snapshot: Dict[str, Any],
) -> nn.Module:
    name = str(model_name).strip().lower()
    cand_kwargs: Dict[str, Any] = {}
    for k, v in (model_cfg or {}).items():
        if k in ("name", "pretrained") or v is None:
            continue
        cand_kwargs[str(k)] = v

    if "use_tide_head" not in cand_kwargs:
        has_tide_head_weights = any(str(k).startswith("tide_head.") for k in state_dict.keys())
        loss_cfg = (config_snapshot or {}).get("loss") or {}
        if has_tide_head_weights or float(loss_cfg.get("lambda_tide_aux", 0.0)) > 0.0:
            cand_kwargs["use_tide_head"] = True

    known_cls: Optional[Any] = None
    reserved_by_factory: set = set()
    if name in (
        "sar_tdt_fpn_full",
        "sar_tdt_fpn_no_tide",
        "sar_tdt_fpn_no_gate",
        "sar_tdt_fpn_early_concat",
        "sar_tdt_unet_full",
        "sar_tdt_unet_no_tide",
        "sar_tdt_unet_no_gate",
        "sar_tdt_unet_early_concat",
    ):
        known_cls = SAROnlyTDTNet
        reserved_by_factory = {"variant", "decoder_type"}
    elif name in (
        "tdt_ms_unified",
        "tdt_ms_s1_s2_no_tide",
        "tdt_ms_sar_only_tide",
        "tdt_ms_sar_only_no_tide",
    ):
        known_cls = UnifiedTDTNet
        reserved_by_factory = {"use_s2", "use_tide"}
    elif name == "s2_ref_only_unet":
        known_cls = S2RefOnlyUNetBaseline
        reserved_by_factory = set()
    elif name in (
        "unet_r18_sar",
        "unet_r18_concat",
        "deeplabv3plus_r18_sar",
        "deeplabv3plus_r18_concat",
        "unet_r18_ms_concat",
    ):
        known_cls = SMPBaseline
        reserved_by_factory = {"arch", "use_tide_concat", "use_s2_ref"}
    elif name == "segformer_b0_concat":
        known_cls = SegFormerBaseline
        reserved_by_factory = {"use_tide_concat"}

    expected_film_scope = (
        str(cand_kwargs["film_scope"])
        if ("film_scope" in cand_kwargs and known_cls in (SAROnlyTDTNet, UnifiedTDTNet))
        else None
    )
    expected_bool_attrs: Dict[str, bool] = {}
    for attr_key in ("use_s2", "use_tide", "use_s2_ref"):
        if attr_key in (model_cfg or {}) and (model_cfg or {})[attr_key] is not None:
            expected_bool_attrs[attr_key] = bool(model_cfg[attr_key])

    if known_cls is not None:
        accepted = _accepted_init_params(known_cls)
        if accepted is not None:
            allowed = accepted - reserved_by_factory
            cand_kwargs = {k: v for k, v in cand_kwargs.items() if k in allowed}

    try:
        fac_sig = inspect.signature(build_model)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in fac_sig.parameters.values()
        )
        if not has_var_kw:
            fac_allowed = set(fac_sig.parameters.keys()) - {"model_name", "pretrained"}
            cand_kwargs = {k: v for k, v in cand_kwargs.items() if k in fac_allowed}
    except (TypeError, ValueError):
        pass

    active_kwargs = dict(cand_kwargs)
    model_inst: Optional[nn.Module] = None
    for _ in range(len(active_kwargs) + 2):
        try:
            model_inst = build_model(name, pretrained=False, **active_kwargs)
            break
        except TypeError as exc:
            m = _UNEXPECTED_KWARG_RE.search(str(exc))
            if m and m.group(1) in active_kwargs and m.group(1) != "film_scope":
                active_kwargs.pop(m.group(1))
                continue
            raise
    if model_inst is None:
        model_inst = build_model(name, pretrained=False)
    if expected_film_scope is not None:
        actual_fs = getattr(model_inst, "film_scope", None)
        if actual_fs != expected_film_scope:
            raise RuntimeError(
                f"Checkpoint film_scope mismatch for {name!r}: expected {expected_film_scope!r}, "
                f"got {actual_fs!r}"
            )
    for attr_key, exp_val in expected_bool_attrs.items():
        if hasattr(model_inst, attr_key):
            act_val = bool(getattr(model_inst, attr_key))
            if act_val is not exp_val:
                raise RuntimeError(
                    f"Checkpoint {attr_key} mismatch for {name!r}: expected {exp_val!r}, "
                    f"got {act_val!r}"
                )
    return model_inst

def load_run_for_diagnostics(
    run_dir: Union[str, Path],
    device: torch.device,
    *,
    processed_dir_override: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    rdir = Path(run_dir)
    ckpt_path = rdir / "best.pt"
    cfg_path = rdir / "config_snapshot.yaml"
    metrics_path = rdir / "metrics.json"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"Invalid checkpoint format in {ckpt_path}")

    config_snapshot: Dict[str, Any] = {}
    if cfg_path.exists():
        loaded_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded_cfg, dict):
            config_snapshot = loaded_cfg

    metrics_json: Dict[str, Any] = {}
    if metrics_path.exists():
        loaded_m = json.loads(metrics_path.read_text(encoding="utf-8"))
        if isinstance(loaded_m, dict):
            metrics_json = loaded_m

    ckpt_model_cfg = ckpt.get("model_cfg")
    cfg_model_cfg = config_snapshot.get("model") if isinstance(config_snapshot.get("model"), dict) else {}
    if isinstance(ckpt_model_cfg, dict) and ckpt_model_cfg:
        merged_model_cfg = dict(cfg_model_cfg)
        merged_model_cfg.update(ckpt_model_cfg)
    else:
        merged_model_cfg = dict(cfg_model_cfg)

    model_name = str(
        ckpt.get("model_name")
        or merged_model_cfg.get("name")
        or metrics_json.get("model_name")
        or ""
    ).strip().lower()
    if not model_name:
        raise ValueError(f"Cannot determine `model_name` for run_dir={rdir}")

    if "stats" not in ckpt or not isinstance(ckpt["stats"], dict):
        raise ValueError(
            f"Zero-leakage guard: checkpoint {ckpt_path} must contain train-only `stats`."
        )
    stats = _deserialize_stats(ckpt["stats"])

    train_sites = [
        str(s)
        for s in (
            ckpt.get("train_sites")
            or metrics_json.get("train_sites")
            or stats.get("sites")
            or config_snapshot.get("sites")
            or []
        )
    ]
    if "sites" not in stats and train_sites:
        stats["sites"] = list(train_sites)

    ckpt_protocol = ckpt.get("protocol")
    protocol = str(
        ckpt_protocol
        or metrics_json.get("protocol")
        or config_snapshot.get("protocol")
        or "pooled"
    ).strip().lower()
    ckpt_target_raw = ckpt.get("target_site")
    target_site_str = str(ckpt_target_raw).strip() if ckpt_target_raw else None
    metrics_target_raw = metrics_json.get("target_site")
    metrics_target_str = str(metrics_target_raw).strip() if metrics_target_raw else None
    if target_site_str and metrics_target_str and target_site_str != metrics_target_str:
        raise ValueError(
            f"Target-site provenance conflict in run_dir={rdir}: "
            f"ckpt.target_site={target_site_str!r} != metrics.target_site={metrics_target_str!r}."
        )

    state_dict = ckpt["model_state_dict"]
    is_non_deep = model_name in NON_DEEP_BASELINE_NAMES
    include_raw_s1_db = model_name in ("sar_zero_param", "sar_linear_stat")

    if is_non_deep:
        base_cfg = config_snapshot.get("baselines") if isinstance(config_snapshot.get("baselines"), dict) else {}
        if model_name == "sar_zero_param":
            zp_cfg = base_cfg.get("sar_zero_param") or {}
            model: nn.Module = SARZeroParamRule(
                stats["s1_mean"],
                stats["s1_std"],
                vv_thr=float(zp_cfg.get("vv_thr", -16.0)),
                vh_thr=float(zp_cfg.get("vh_thr", -22.0)),
                scale=float(zp_cfg.get("scale", 2.0)),
            )
        elif model_name == "sar_linear_stat":
            lin_cfg = base_cfg.get("sar_linear_stat") or {}
            model = SARLinearBaseline(
                stats["s1_mean"],
                stats["s1_std"],
                max_samples=int(lin_cfg.get("max_samples", 50000)),
            )
            model.is_fitted = True
        elif model_name == "tide_only_stat":
            cond_dim = int(state_dict["inund_w"].numel()) if "inund_w" in state_dict else 5
            model = TideOnlyLogisticBaseline(cond_dim=cond_dim)
            model.is_fitted = True
        else:
            raise ValueError(f"Unsupported non-deep baseline: {model_name!r}")
        model.load_state_dict(state_dict, strict=True)
    else:
        model = _build_deep_model_safely(
            model_name, merged_model_cfg, state_dict, config_snapshot
        )
        model.load_state_dict(state_dict, strict=True)

    model = model.to(device)
    model.eval()

    if processed_dir_override is not None:
        processed_dir = Path(processed_dir_override)
    else:
        p_cfg = config_snapshot.get("paths") if isinstance(config_snapshot.get("paths"), dict) else {}
        processed_dir = Path(p_cfg.get("processed_dir", "data/processed_multisource"))

    data_cfg = config_snapshot.get("data") if isinstance(config_snapshot.get("data"), dict) else {}
    loss_cfg = config_snapshot.get("loss") if isinstance(config_snapshot.get("loss"), dict) else {}
    s2_qc_filter = str(data_cfg.get("s2_qc_filter", "usable"))
    eval_stack_len = int(data_cfg.get("eval_stack_len", 8))
    mono_min_delta_h_m = float(data_cfg.get("mono_min_delta_h_m", 0.30))
    max_mono_pairs_per_patch = data_cfg.get("max_mono_pairs_per_patch", 32)
    if max_mono_pairs_per_patch is not None:
        max_mono_pairs_per_patch = int(max_mono_pairs_per_patch)
    lambda_mono_real = (
        float(loss_cfg["lambda_mono_real"])
        if loss_cfg.get("lambda_mono_real") is not None
        else float(loss_cfg.get("lambda_mono", 0.0))
    )
    lambda_mono_cf = float(loss_cfg.get("lambda_mono_cf", 0.0))
    preset_id = ckpt.get("preset") or metrics_json.get("preset") or config_snapshot.get("preset")

    has_ckpt_offshore = "use_offshore_tide" in ckpt
    ckpt_offshore: Optional[bool] = None
    if has_ckpt_offshore:
        raw_ckpt_off = ckpt["use_offshore_tide"]
        if not isinstance(raw_ckpt_off, bool):
            raise ValueError(
                f"Invalid non-boolean ckpt.use_offshore_tide={raw_ckpt_off!r} "
                f"(type={type(raw_ckpt_off).__name__}) in run_dir={rdir}."
            )
        ckpt_offshore = raw_ckpt_off

    has_metrics_offshore = "use_offshore_tide" in metrics_json
    metrics_offshore: Optional[bool] = None
    if has_metrics_offshore:
        raw_metrics_off = metrics_json["use_offshore_tide"]
        if not isinstance(raw_metrics_off, bool):
            raise ValueError(
                f"Invalid non-boolean metrics.use_offshore_tide={raw_metrics_off!r} "
                f"(type={type(raw_metrics_off).__name__}) in run_dir={rdir}."
            )
        metrics_offshore = raw_metrics_off

    if has_ckpt_offshore and has_metrics_offshore:
        if ckpt_offshore is not metrics_offshore:
            raise ValueError(
                f"Tide-domain provenance conflict in run_dir={rdir}: "
                f"ckpt.use_offshore_tide={ckpt_offshore!r} != metrics.use_offshore_tide={metrics_offshore!r}."
            )
    if has_ckpt_offshore:
        use_offshore_explicit: Optional[bool] = ckpt_offshore
    elif has_metrics_offshore:
        use_offshore_explicit = metrics_offshore
    else:
        use_offshore_explicit = None
    use_offshore_default = use_offshore_explicit if use_offshore_explicit is not None else False

    return {
        "run_id": rdir.name,
        "run_dir": str(rdir),
        "model_name": model_name,
        "is_deep_model": not is_non_deep,
        "include_raw_s1_db": include_raw_s1_db,
        "supports_s2_ref": bool(getattr(model, "supports_s2_ref", False)),
        "supports_s2_fallback": bool(getattr(model, "supports_s2_fallback", False)),
        "protocol": protocol,
        "ckpt_protocol": str(ckpt_protocol).strip().lower() if ckpt_protocol else None,
        "train_sites": train_sites,
        "target_site": target_site_str,
        "use_offshore_explicit": use_offshore_explicit,
        "use_offshore_default": use_offshore_default,
        "stats": stats,
        "processed_dir": processed_dir,
        "s2_qc_filter": s2_qc_filter,
        "eval_stack_len": eval_stack_len,
        "mono_min_delta_h_m": mono_min_delta_h_m,
        "max_mono_pairs_per_patch": max_mono_pairs_per_patch,
        "lambda_mono_real": lambda_mono_real,
        "lambda_mono_cf": lambda_mono_cf,
        "preset": str(preset_id) if preset_id is not None else None,
        "model": model,
        "model_cfg": merged_model_cfg,
    }

def _resolve_split_label_and_patch_keys(split: str, s2_qc_filter: str) -> Tuple[str, str]:
    clean = s2_qc_filter == "clean_only"
    if split == "val":
        return ("val_static_clean" if clean else "val_static"), "val"
    if split == "test_double":
        return ("test_double_clean" if clean else "test_double"), "test"
    if split == "test_spatial":
        return ("test_static_clean" if clean else "test_static"), "test"
    if split == "loso_test":
        return ("loso_all_clean" if clean else "loso_all"), "loso_test"
    raise ValueError(f"Unsupported diagnostic split={split!r}; expected one of {VALID_DIAG_SPLITS}")

def _resolve_s2_source_overlap(split: str) -> Optional[bool]:
    if split == "test_spatial":
        return True
    if split == "test_double":
        return False
    if split == "loso_test":
        return None
    return True

def _extract_site_astro_ref(zroot: Any, sp_info: Dict[str, Any]) -> Dict[str, Optional[float]]:
    astro_ref = (
        zroot["s1"].attrs.get("astro_tide_ref")
        or zroot.attrs.get("astro_tide_ref")
        or sp_info.get("astro_tide_ref")
        or {}
    )
    if not isinstance(astro_ref, dict):
        astro_ref = {}

    p05_raw = astro_ref.get("p05")
    p95_raw = astro_ref.get("p95")
    tr_raw = astro_ref.get("tidal_range_p05_p95_m")

    p05 = float(p05_raw) if (p05_raw is not None and np.isfinite(float(p05_raw))) else None
    p95 = float(p95_raw) if (p95_raw is not None and np.isfinite(float(p95_raw))) else None
    if tr_raw is not None and np.isfinite(float(tr_raw)):
        tr = float(tr_raw)
    elif p05 is not None and p95 is not None:
        tr = float(p95 - p05)
    else:
        tr = None

    return {
        "p05": p05,
        "p95": p95,
        "tidal_range_p05_p95_m": tr,
    }

def _assign_fixed_bins_2d(
    values: np.ndarray,
    valid_mask: np.ndarray,
    bin_specs: Sequence[Tuple[str, float, float]],
) -> np.ndarray:
    out = np.full(values.shape, -1, dtype=np.int8)
    vm = valid_mask & np.isfinite(values)
    if not vm.any():
        return out
    for bid, (_label, lo, hi) in enumerate(bin_specs):
        in_b = vm.copy()
        if math.isfinite(lo):
            in_b &= values >= lo
        if math.isfinite(hi):
            in_b &= values < hi
        out[in_b] = np.int8(bid)
    return out

def _assign_empirical_quartiles_2d(
    values: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
    out = np.full(values.shape, -1, dtype=np.int8)
    vm = valid_mask & np.isfinite(values)
    vals = values[vm].astype(np.float64)
    if vals.size == 0:
        return out, None
    q25, q50, q75 = [float(x) for x in np.percentile(vals, [25.0, 50.0, 75.0])]
    out[vm & (values < q25)] = np.int8(0)
    out[vm & (values >= q25) & (values < q50)] = np.int8(1)
    out[vm & (values >= q50) & (values < q75)] = np.int8(2)
    out[vm & (values >= q75)] = np.int8(3)
    cutpoints = {
        "n_unique_px": int(vals.size),
        "min": float(np.min(vals)),
        "q25": q25,
        "q50": q50,
        "q75": q75,
        "max": float(np.max(vals)),
    }
    return out, cutpoints

def _build_site_stratification_data(
    processed_dir: Path,
    site_name: str,
    *,
    split: str,
    use_offshore_tide: bool,
    s2_qc_filter: str,
) -> Dict[str, Any]:
    sdir = processed_dir / site_name
    zpath = sdir / f"{site_name}.zarr"
    sp_path = sdir / "splits_and_coverage.json"
    if not zpath.exists() or not sp_path.exists():
        raise FileNotFoundError(f"Processed site artifacts missing under {sdir}")

    sp_info = json.loads(sp_path.read_text(encoding="utf-8"))
    zroot = zarr.open_group(str(zpath), mode="r")

    astro_ref = _extract_site_astro_ref(zroot, sp_info)
    label_tag, patch_key = _resolve_split_label_and_patch_keys(split, s2_qc_filter)
    patch_size = int(sp_info["spatial_split"]["patch_size"])
    patches = [(int(y), int(x)) for y, x in sp_info["spatial_split"]["patches"][patch_key]]

    g_s1 = zroot["s1"]
    s1_split_id = np.asarray(g_s1["split_id"][:], dtype=np.int8)
    if split == "val":
        s1_indices = [int(i) for i in np.nonzero(s1_split_id == 1)[0].tolist()]
    elif split == "test_double":
        s1_indices = [int(i) for i in np.nonzero(s1_split_id == 2)[0].tolist()]
    else:
        s1_indices = list(range(int(s1_split_id.shape[0])))

    h_arr = np.asarray(
        g_s1["h_offshore_m" if use_offshore_tide else "h_eff_m"][:],
        dtype=np.float32,
    )
    mjd_arr = np.asarray(g_s1["mjd"][:], dtype=np.float64)
    scene_ids = [str(s) for s in list(g_s1.attrs["scene_ids"])]
    s1_sentinel = int(g_s1.attrs.get("nodata_int16", S1_NODATA_INT16))
    s1_scale = float(g_s1.attrs.get("scale", 0.01))

    finite_s1 = [t for t in s1_indices if np.isfinite(float(h_arr[t]))]
    if finite_s1:
        h_med = float(np.median([float(h_arr[t]) for t in finite_s1]))
        low_mid_s1_indices = [t for t in finite_s1 if float(h_arr[t]) <= h_med + 1e-7]
        radar_vh_available = True
    else:
        h_med = None
        low_mid_s1_indices = []
        radar_vh_available = False

    if split in ("test_spatial", "loso_test"):
        indep_scheme = "2022_to_2023"
        indep_ref_all = [
            t for t in s1_indices if np.isfinite(float(mjd_arr[t])) and float(mjd_arr[t]) < MJD_2023_START
        ]
        indep_eval_indices = [
            t for t in s1_indices if np.isfinite(float(mjd_arr[t])) and float(mjd_arr[t]) >= MJD_2023_START
        ]
    else:
        indep_scheme = "train_t_to_test_t" if split == "test_double" else "train_t_to_val_t"
        indep_ref_all = [int(i) for i in np.nonzero(s1_split_id == 0)[0].tolist()]
        indep_eval_indices = list(s1_indices)

    indep_ref_finite = [t for t in indep_ref_all if np.isfinite(float(h_arr[t]))]
    if indep_ref_finite:
        indep_h_med: Optional[float] = float(np.median([float(h_arr[t]) for t in indep_ref_finite]))
        indep_ref_low_mid = [t for t in indep_ref_finite if float(h_arr[t]) <= indep_h_med + 1e-7]
        indep_radar_available = bool(len(indep_ref_low_mid) > 0 and len(indep_eval_indices) > 0)
    else:
        indep_h_med = None
        indep_ref_low_mid = []
        indep_radar_available = False
    indep_eval_scene_ids = {scene_ids[t] for t in indep_eval_indices if 0 <= t < len(scene_ids)}

    g_lbl = zroot["labels"][label_tag]
    g_static = zroot["static"]
    height, width = int(g_lbl["zone"].shape[0]), int(g_lbl["zone"].shape[1])

    in_eval_patches = np.zeros((height, width), dtype=bool)
    zone_2d = np.full((height, width), IGNORE_INDEX, dtype=np.int16)
    zone_valid_2d = np.zeros((height, width), dtype=bool)
    coastal_conn_2d = np.zeros((height, width), dtype=bool)
    dist_2d = np.full((height, width), np.nan, dtype=np.float32)

    z_zone = g_lbl["zone"]
    z_zone_valid = g_lbl["zone_valid"]
    z_cc = g_static["coastal_conn"]
    z_dist = g_static["dist_to_water_m"]

    for y0, x0 in patches:
        y1, x1 = y0 + patch_size, x0 + patch_size
        in_eval_patches[y0:y1, x0:x1] = True
        zone_2d[y0:y1, x0:x1] = np.asarray(z_zone[y0:y1, x0:x1], dtype=np.int16)
        zone_valid_2d[y0:y1, x0:x1] = np.asarray(z_zone_valid[y0:y1, x0:x1], dtype=bool)
        coastal_conn_2d[y0:y1, x0:x1] = np.asarray(z_cc[y0:y1, x0:x1], dtype=bool)
        dist_2d[y0:y1, x0:x1] = np.asarray(z_dist[y0:y1, x0:x1], dtype=np.float32)

    vh_sum = np.zeros((height, width), dtype=np.float64)
    crosspol_sum = np.zeros((height, width), dtype=np.float64)
    radar_cnt = np.zeros((height, width), dtype=np.int32)

    vh_indep_sum = np.zeros((height, width), dtype=np.float64)
    crosspol_indep_sum = np.zeros((height, width), dtype=np.float64)
    radar_indep_cnt = np.zeros((height, width), dtype=np.int32)

    low_mid_set = set(low_mid_s1_indices)
    indep_ref_set = set(indep_ref_low_mid)
    eval_split_set = set(s1_indices)
    all_s1_read_indices = sorted(low_mid_set | indep_ref_set | eval_split_set)
    s1_frame_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    bb_y0 = bb_y1 = bb_x0 = bb_x1 = 0
    eval_sub = np.zeros((0, 0), dtype=bool)

    if patches and all_s1_read_indices:
        z_s1_raw = g_s1["raw_int16"]
        ys_eval, xs_eval = np.nonzero(in_eval_patches)
        bb_y0, bb_y1 = int(ys_eval.min()), int(ys_eval.max()) + 1
        bb_x0, bb_x1 = int(xs_eval.min()), int(xs_eval.max()) + 1
        eval_sub = in_eval_patches[bb_y0:bb_y1, bb_x0:bb_x1]

        for t_idx in all_s1_read_indices:
            raw_sub = np.asarray(
                z_s1_raw[t_idx, :, bb_y0:bb_y1, bb_x0:bb_x1], dtype=np.int16
            )
            db_sub, valid_sub = decode_s1_db_and_valid(
                raw_sub, sentinel=s1_sentinel, scale=s1_scale, reduce_channel_axis=0
            )
            use_m = valid_sub & eval_sub
            if t_idx in eval_split_set:
                s1_frame_cache[t_idx] = (
                    db_sub[0].astype(np.float32, copy=False),
                    db_sub[1].astype(np.float32, copy=False),
                    use_m,
                )
            if not use_m.any():
                continue
            vv_sub = db_sub[0].astype(np.float64, copy=False)
            vh_sub = db_sub[1].astype(np.float64, copy=False)
            if t_idx in low_mid_set:
                vh_sum[bb_y0:bb_y1, bb_x0:bb_x1][use_m] += vh_sub[use_m]
                crosspol_sum[bb_y0:bb_y1, bb_x0:bb_x1][use_m] += (vh_sub - vv_sub)[use_m]
                radar_cnt[bb_y0:bb_y1, bb_x0:bb_x1][use_m] += 1
            if t_idx in indep_ref_set:
                vh_indep_sum[bb_y0:bb_y1, bb_x0:bb_x1][use_m] += vh_sub[use_m]
                crosspol_indep_sum[bb_y0:bb_y1, bb_x0:bb_x1][use_m] += (vh_sub - vv_sub)[use_m]
                radar_indep_cnt[bb_y0:bb_y1, bb_x0:bb_x1][use_m] += 1

    has_radar = in_eval_patches & (radar_cnt > 0)
    vh_mean_2d = np.full((height, width), np.nan, dtype=np.float32)
    vh_minus_vv_mean_2d = np.full((height, width), np.nan, dtype=np.float32)
    if has_radar.any():
        vh_mean_2d[has_radar] = (vh_sum[has_radar] / radar_cnt[has_radar]).astype(np.float32)
        vh_minus_vv_mean_2d[has_radar] = (
            crosspol_sum[has_radar] / radar_cnt[has_radar]
        ).astype(np.float32)

    has_radar_indep = in_eval_patches & (radar_indep_cnt > 0)
    vh_indep_mean_2d = np.full((height, width), np.nan, dtype=np.float32)
    vh_minus_vv_indep_mean_2d = np.full((height, width), np.nan, dtype=np.float32)
    if has_radar_indep.any():
        vh_indep_mean_2d[has_radar_indep] = (
            vh_indep_sum[has_radar_indep] / radar_indep_cnt[has_radar_indep]
        ).astype(np.float32)
        vh_minus_vv_indep_mean_2d[has_radar_indep] = (
            crosspol_indep_sum[has_radar_indep] / radar_indep_cnt[has_radar_indep]
        ).astype(np.float32)

    allow_optical_canopy = split != "loso_test"
    ndvi_med_2d: Optional[np.ndarray] = None
    clear_frac_2d: Optional[np.ndarray] = None
    if allow_optical_canopy:
        ndvi_med_2d = np.full((height, width), np.nan, dtype=np.float32)
        clear_frac_2d = np.zeros((height, width), dtype=np.float32)
        z_prior = g_static["static_canopy_prior"]
        for y0, x0 in patches:
            y1, x1 = y0 + patch_size, x0 + patch_size
            prior_p = np.asarray(z_prior[:, y0:y1, x0:x1], dtype=np.float32)
            ndvi_med_2d[y0:y1, x0:x1] = prior_p[0]
            clear_frac_2d[y0:y1, x0:x1] = prior_p[3]

    valid_z = in_eval_patches & zone_valid_2d & (zone_2d != IGNORE_INDEX)
    mangrove_mask = valid_z & ((zone_2d == 2) | (zone_2d == 3))

    axis_maps: Dict[str, np.ndarray] = {}
    axis_labels: Dict[str, Tuple[str, ...]] = {}

    hz_map = np.full((height, width), -1, dtype=np.int8)
    for bid, (_lbl, cid) in enumerate(HYDRO_ZONE_BINS):
        hz_map[valid_z & (zone_2d == cid)] = np.int8(bid)
    axis_maps["hydrological_zone"] = hz_map
    axis_labels["hydrological_zone"] = tuple(lbl for lbl, _ in HYDRO_ZONE_BINS)

    optical_quartiles_meta: Optional[Dict[str, float]] = None
    if allow_optical_canopy and ndvi_med_2d is not None and clear_frac_2d is not None:
        opt_valid = mangrove_mask & (clear_frac_2d > 0.0) & np.isfinite(ndvi_med_2d)
        axis_maps["optical_ndvi_fixed"] = _assign_fixed_bins_2d(
            ndvi_med_2d, opt_valid, OPTICAL_NDVI_FIXED_BINS
        )
        axis_labels["optical_ndvi_fixed"] = tuple(lbl for lbl, _, _ in OPTICAL_NDVI_FIXED_BINS)

        opt_q_map, optical_quartiles_meta = _assign_empirical_quartiles_2d(
            ndvi_med_2d, opt_valid
        )
        axis_maps["optical_ndvi_quartile"] = opt_q_map
        axis_labels["optical_ndvi_quartile"] = QUARTILE_LABELS

    radar_valid = mangrove_mask & has_radar & np.isfinite(vh_mean_2d)
    axis_maps["radar_vh_fixed"] = _assign_fixed_bins_2d(
        vh_mean_2d, radar_valid, RADAR_VH_FIXED_BINS
    )
    axis_labels["radar_vh_fixed"] = tuple(lbl for lbl, _, _ in RADAR_VH_FIXED_BINS)

    radar_q_map, radar_quartiles_meta = _assign_empirical_quartiles_2d(
        vh_mean_2d, radar_valid
    )
    axis_maps["radar_vh_quartile"] = radar_q_map
    axis_labels["radar_vh_quartile"] = QUARTILE_LABELS

    indep_axis_maps: Dict[str, np.ndarray] = {}
    indep_axis_labels: Dict[str, Tuple[str, ...]] = {}
    radar_indep_valid = mangrove_mask & has_radar_indep & np.isfinite(vh_indep_mean_2d)
    indep_axis_maps["radar_vh_indep_fixed"] = _assign_fixed_bins_2d(
        vh_indep_mean_2d, radar_indep_valid, RADAR_VH_FIXED_BINS
    )
    indep_axis_labels["radar_vh_indep_fixed"] = tuple(lbl for lbl, _, _ in RADAR_VH_FIXED_BINS)

    radar_indep_q_map, radar_indep_quartiles_meta = _assign_empirical_quartiles_2d(
        vh_indep_mean_2d, radar_indep_valid
    )
    indep_axis_maps["radar_vh_indep_quartile"] = radar_indep_q_map
    indep_axis_labels["radar_vh_indep_quartile"] = QUARTILE_LABELS

    dist_coastal_valid = in_eval_patches & coastal_conn_2d & np.isfinite(dist_2d)
    axis_maps["dist_to_water_coastal"] = _assign_fixed_bins_2d(
        dist_2d, dist_coastal_valid, DIST_TO_WATER_BINS
    )
    axis_labels["dist_to_water_coastal"] = tuple(lbl for lbl, _, _ in DIST_TO_WATER_BINS)

    dist_mg_valid = mangrove_mask & np.isfinite(dist_2d)
    axis_maps["dist_to_water_mangrove"] = _assign_fixed_bins_2d(
        dist_2d, dist_mg_valid, DIST_TO_WATER_BINS
    )
    axis_labels["dist_to_water_mangrove"] = tuple(lbl for lbl, _, _ in DIST_TO_WATER_BINS)

    site_scope_masks: Dict[str, np.ndarray] = {
        "coastal_all": in_eval_patches & coastal_conn_2d,
        "C1": valid_z & (zone_2d == 1),
        "C2": valid_z & (zone_2d == 2),
        "C3": valid_z & (zone_2d == 3),
        "mangrove_C2_C3": mangrove_mask,
    }

    def _compute_mask_radar_slope(
        mask_2d: np.ndarray, frame_indices: Sequence[int]
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        if (not patches) or (not frame_indices) or (not mask_2d.any()):
            return (
                compute_deseasonalized_radar_tide_slope([], [], [], [], min_frames=RADAR_SLOPE_MIN_FRAMES),
                None,
            )
        mask_sub = mask_2d[bb_y0:bb_y1, bb_x0:bb_x1]
        if not mask_sub.any():
            return (
                compute_deseasonalized_radar_tide_slope([], [], [], [], min_frames=RADAR_SLOPE_MIN_FRAMES),
                None,
            )
        mjd_l: List[float] = []
        h_l: List[float] = []
        vv_l: List[float] = []
        vh_l: List[float] = []
        for t_idx in frame_indices:
            cached_f = s1_frame_cache.get(t_idx)
            if cached_f is None:
                continue
            hv = float(h_arr[t_idx])
            mv = float(mjd_arr[t_idx])
            if not (math.isfinite(hv) and math.isfinite(mv)):
                continue
            vv_f, vh_f, use_m = cached_f
            m_t = use_m & mask_sub
            if not m_t.any():
                continue
            vv_mean = float(np.mean(vv_f[m_t], dtype=np.float64))
            vh_mean = float(np.mean(vh_f[m_t], dtype=np.float64))
            if math.isfinite(vv_mean) and math.isfinite(vh_mean):
                mjd_l.append(mv)
                h_l.append(hv)
                vv_l.append(vv_mean)
                vh_l.append(vh_mean)

        r_h, r_vv, r_vh, n_f, rank_x = _deseasonalize_series(mjd_l, h_l, vv_l, vh_l)
        df = int(n_f - rank_x - 1)
        slope_dict = _partial_slope_from_residuals(
            r_h, r_vv, r_vh, n_frames=n_f, df=df, min_frames=RADAR_SLOPE_MIN_FRAMES
        )
        resid_bundle = (
            {"r_h": r_h, "r_vv": r_vv, "r_vh": r_vh, "n_frames": n_f, "rank_x": rank_x}
            if n_f > rank_x
            else None
        )
        return slope_dict, resid_bundle

    def _build_axis_spatial_stats(
        maps_dict: Dict[str, np.ndarray],
        labels_dict: Dict[str, Tuple[str, ...]],
        *,
        vh_2d_src: np.ndarray,
        xpol_2d_src: np.ndarray,
        has_radar_src: np.ndarray,
        slope_frame_indices: Sequence[int],
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        out_stats: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for axis_name, bin_map in maps_dict.items():
            s_dict: Dict[str, Dict[str, Any]] = {}
            for bid, label in enumerate(labels_dict[axis_name]):
                m = bin_map == bid
                n_uniq = int(m.sum())
                vh_m = m & has_radar_src
                mean_vh = float(np.mean(vh_2d_src[vh_m])) if vh_m.any() else None
                mean_xpol = float(np.mean(xpol_2d_src[vh_m])) if vh_m.any() else None
                if allow_optical_canopy and ndvi_med_2d is not None and clear_frac_2d is not None:
                    nv_m = m & (clear_frac_2d > 0.0) & np.isfinite(ndvi_med_2d)
                    mean_ndvi = float(np.mean(ndvi_med_2d[nv_m])) if nv_m.any() else None
                else:
                    mean_ndvi = None
                slope_info, resid_info = _compute_mask_radar_slope(m, slope_frame_indices)
                s_dict[label] = {
                    "n_unique_px": n_uniq,
                    "mean_vh_db": mean_vh,
                    "mean_vh_minus_vv_db": mean_xpol,
                    "mean_ndvi_med": mean_ndvi,
                    "radar_tide_slope": slope_info,
                    "radar_tide_residuals": resid_info,
                    "n_radar_valid_px": int(vh_m.sum()),
                    "sum_vh_db": float(np.sum(vh_2d_src[vh_m], dtype=np.float64)) if vh_m.any() else 0.0,
                    "sum_vh_minus_vv_db": (
                        float(np.sum(xpol_2d_src[vh_m], dtype=np.float64)) if vh_m.any() else 0.0
                    ),
                    "n_ndvi_valid_px": (
                        int((m & (clear_frac_2d > 0.0) & np.isfinite(ndvi_med_2d)).sum())
                        if (allow_optical_canopy and ndvi_med_2d is not None and clear_frac_2d is not None)
                        else 0
                    ),
                    "sum_ndvi_med": (
                        float(
                            np.sum(
                                ndvi_med_2d[m & (clear_frac_2d > 0.0) & np.isfinite(ndvi_med_2d)],
                                dtype=np.float64,
                            )
                        )
                        if (allow_optical_canopy and ndvi_med_2d is not None and clear_frac_2d is not None)
                        else 0.0
                    ),
                }
            out_stats[axis_name] = s_dict
        return out_stats

    stratum_spatial_stats = _build_axis_spatial_stats(
        axis_maps,
        axis_labels,
        vh_2d_src=vh_mean_2d,
        xpol_2d_src=vh_minus_vv_mean_2d,
        has_radar_src=has_radar,
        slope_frame_indices=s1_indices,
    )
    indep_stratum_spatial_stats = _build_axis_spatial_stats(
        indep_axis_maps,
        indep_axis_labels,
        vh_2d_src=vh_indep_mean_2d,
        xpol_2d_src=vh_minus_vv_indep_mean_2d,
        has_radar_src=has_radar_indep,
        slope_frame_indices=indep_eval_indices,
    )

    site_scope_spatial_stats: Dict[str, Dict[str, Any]] = {}
    for scope_lbl, m in site_scope_masks.items():
        n_uniq = int(m.sum())
        vh_m = m & has_radar
        slope_info, _resid_info = _compute_mask_radar_slope(m, s1_indices)
        site_scope_spatial_stats[scope_lbl] = {
            "n_unique_px": n_uniq,
            "mean_vh_db": float(np.mean(vh_mean_2d[vh_m])) if vh_m.any() else None,
            "mean_vh_minus_vv_db": (
                float(np.mean(vh_minus_vv_mean_2d[vh_m])) if vh_m.any() else None
            ),
            "radar_tide_slope": slope_info,
        }
    s1_frame_cache.clear()

    covariate_summary = {
        "site": site_name,
        "split": split,
        "height": height,
        "width": width,
        "patch_size": patch_size,
        "n_eval_patches": int(len(patches)),
        "n_unique_eval_px": int(in_eval_patches.sum()),
        "n_unique_mangrove_px": int(mangrove_mask.sum()),
        "astro_p05_m": astro_ref["p05"],
        "astro_p95_m": astro_ref["p95"],
        "tidal_range_p05_p95_m": astro_ref["tidal_range_p05_p95_m"],
        "use_offshore_tide": bool(use_offshore_tide),
        "n_total_split_s1_frames": int(len(s1_indices)),
        "n_low_mid_tide_s1_frames": int(len(low_mid_s1_indices)),
        "low_mid_tide_median_m": h_med,
        "radar_vh_available": bool(radar_vh_available),
        "radar_vh_status": "tide_controlled_low_mid" if radar_vh_available else "unavailable_no_finite_tide",
        "radar_vh_quartiles_db": radar_quartiles_meta if radar_vh_available else None,
        "radar_vh_time_independent": {
            "scheme": indep_scheme,
            "available": bool(indep_radar_available and has_radar_indep.any()),
            "n_ref_total_frames": int(len(indep_ref_all)),
            "n_ref_low_mid_frames": int(len(indep_ref_low_mid)),
            "ref_low_mid_median_m": indep_h_med,
            "n_eval_frames": int(len(indep_eval_indices)),
            "quartiles_db": radar_indep_quartiles_meta if indep_radar_available else None,
        },
        "optical_ndvi_omitted_loso_guard": bool(not allow_optical_canopy),
        "optical_ndvi_quartiles": optical_quartiles_meta if allow_optical_canopy else None,
        "s2_source_overlap": _resolve_s2_source_overlap(split),
    }

    cache_provenance = {
        "processed_dir": os.path.normcase(str(processed_dir.resolve())),
        "site": os.path.normcase(str((processed_dir / site_name).resolve())),
        "split": str(split),
        "use_offshore_tide": bool(use_offshore_tide),
        "s2_qc_filter": str(s2_qc_filter),
        "has_optical_axes": bool(allow_optical_canopy),
    }

    return {
        "site": site_name,
        "height": height,
        "width": width,
        "patch_size": patch_size,
        "cache_provenance": cache_provenance,
        "axis_maps": axis_maps,
        "axis_labels": axis_labels,
        "indep_axis_maps": indep_axis_maps,
        "indep_axis_labels": indep_axis_labels,
        "indep_eval_scene_ids": indep_eval_scene_ids,
        "indep_eval_indices": list(indep_eval_indices),
        "split_s1_indices": list(s1_indices),
        "indep_stratum_spatial_stats": indep_stratum_spatial_stats,
        "site_scope_masks": site_scope_masks,
        "stratum_spatial_stats": stratum_spatial_stats,
        "site_scope_spatial_stats": site_scope_spatial_stats,
        "covariate_summary": covariate_summary,
    }

def build_site_stratification_cache(
    processed_dir: Union[str, Path],
    eval_sites: Sequence[str],
    *,
    split: str,
    use_offshore_tide: bool,
    s2_qc_filter: str = "usable",
) -> Dict[str, Dict[str, Any]]:
    pdir = Path(processed_dir)
    return {
        str(sname): _build_site_stratification_data(
            pdir,
            str(sname),
            split=split,
            use_offshore_tide=use_offshore_tide,
            s2_qc_filter=s2_qc_filter,
        )
        for sname in eval_sites
    }

class _StratumAcc:

    def __init__(self) -> None:
        self.dyn_probs: List[np.ndarray] = []
        self.dyn_tgts: List[np.ndarray] = []
        self.within_px = _WithinPixelAcc()
        self.hydro_preds: List[np.ndarray] = []
        self.hydro_gts: List[np.ndarray] = []
        self.pair_all = _PairStatsAcc()
        self.pair_same_phase = _PairStatsAcc()
        self.sweep = _SweepStatsAcc()
        self.has_nonfinite_dyn: bool = False
        self.has_nonfinite_hydro: bool = False
        self.has_nonfinite_pair: bool = False
        self.has_nonfinite_sweep: bool = False
        self.n_nonfinite_px: int = 0

    def update_dynamic(
        self,
        probs: np.ndarray,
        tgts: np.ndarray,
        mask: np.ndarray,
        *,
        site: str = "",
        patch_yx: Tuple[int, int] = (0, 0),
        scene_id: str = "",
        donor_scene_id: Optional[str] = None,
        h_val: float = math.nan,
        grid_width: Optional[int] = None,
    ) -> None:
        if not mask.any():
            return
        pv = probs[mask]
        yv = tgts[mask]
        if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(yv))):
            self.has_nonfinite_dyn = True
            self.n_nonfinite_px += int((~np.isfinite(pv)).sum())
            return
        self.dyn_probs.append(pv.astype(np.float32, copy=False))
        self.dyn_tgts.append(yv.astype(np.float32, copy=False))
        if donor_scene_id is not None and str(donor_scene_id) != "":
            self.within_px.update(
                site=site,
                patch_yx=patch_yx,
                scene_id=scene_id,
                donor_scene_id=donor_scene_id,
                h_val=h_val,
                probs_2d=probs,
                tgts_2d=tgts,
                mask_2d=mask,
                grid_width=grid_width,
            )

    def update_hydro(self, pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> None:
        if not mask.any():
            return
        pv = pred[mask]
        gv = gt[mask]
        if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(gv))):
            self.has_nonfinite_hydro = True
            self.n_nonfinite_px += int((~np.isfinite(pv)).sum())
            return
        self.hydro_preds.append(pv.astype(np.float32, copy=False))
        self.hydro_gts.append(gv.astype(np.float32, copy=False))

    def update_pair(
        self,
        p_low: np.ndarray,
        p_high: np.ndarray,
        mask: np.ndarray,
        *,
        same_phase: bool,
        eps: float,
    ) -> None:
        if not mask.any():
            return
        pl = p_low[mask]
        ph = p_high[mask]
        if not (np.all(np.isfinite(pl)) and np.all(np.isfinite(ph))):
            self.has_nonfinite_pair = True
            self.n_nonfinite_px += int(((~np.isfinite(pl)) | (~np.isfinite(ph))).sum())
            return
        self.pair_all.update(p_low, p_high, mask, eps=eps)
        if same_phase:
            self.pair_same_phase.update(p_low, p_high, mask, eps=eps)

    def update_sweep(
        self,
        p05: np.ndarray,
        p_mid: np.ndarray,
        p95: np.ndarray,
        mask: np.ndarray,
        *,
        eps: float,
    ) -> None:
        if not mask.any():
            return
        a05, amid, a95 = p05[mask], p_mid[mask], p95[mask]
        if not (np.all(np.isfinite(a05)) and np.all(np.isfinite(amid)) and np.all(np.isfinite(a95))):
            self.has_nonfinite_sweep = True
            self.n_nonfinite_px += int(
                ((~np.isfinite(a05)) | (~np.isfinite(amid)) | (~np.isfinite(a95))).sum()
            )
            return
        self.sweep.update(p05, p_mid, p95, mask, eps=eps)

    def finalize(
        self,
        *,
        n_unique_px: int,
        n_unique_dyn_px: int,
        min_unique_px: int,
        mean_vh_db: Optional[float] = None,
        mean_vh_minus_vv_db: Optional[float] = None,
        mean_ndvi_med: Optional[float] = None,
        radar_tide_slope: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self.has_nonfinite_dyn:
            dyn = _compute_binary_prob_metrics(
                np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            )
            n_eval_obs_px = 0
            n_pos_px = 0
            dyn["n_pos_px"] = 0
            within_px_res = _WithinPixelAcc().finalize()
        else:
            p_cat = (
                np.concatenate(self.dyn_probs)
                if self.dyn_probs
                else np.zeros((0,), dtype=np.float32)
            )
            y_cat = (
                np.concatenate(self.dyn_tgts)
                if self.dyn_tgts
                else np.zeros((0,), dtype=np.float32)
            )
            dyn = _compute_binary_prob_metrics(p_cat, y_cat)
            n_eval_obs_px = int(dyn["n_px"])
            n_pos_px = int(np.sum(y_cat >= 0.5)) if y_cat.size > 0 else 0
            dyn["n_pos_px"] = n_pos_px
            within_px_res = self.within_px.finalize()

        dyn["within_px_tAUC"] = within_px_res["temporal_concordance"]
        dyn["within_pixel"] = within_px_res

        if self.has_nonfinite_hydro:
            hydro = _compute_regression_metrics(
                np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            )
            hydro["pred_mean"] = None
            hydro["gt_mean"] = None
        else:
            hp_cat = (
                np.concatenate(self.hydro_preds)
                if self.hydro_preds
                else np.zeros((0,), dtype=np.float32)
            )
            hg_cat = (
                np.concatenate(self.hydro_gts)
                if self.hydro_gts
                else np.zeros((0,), dtype=np.float32)
            )
            hydro = _compute_regression_metrics(hp_cat, hg_cat)
            hydro["pred_mean"] = (
                float(np.mean(hp_cat)) if (hp_cat.size > 0 and np.all(np.isfinite(hp_cat))) else None
            )
            hydro["gt_mean"] = (
                float(np.mean(hg_cat)) if (hg_cat.size > 0 and np.all(np.isfinite(hg_cat))) else None
            )

        if self.has_nonfinite_pair:
            pair_all = {"n_px": 0, "mvr": None, "mean_viol": None, "mean_dp": None}
            pair_sp = {"n_px": 0, "mvr": None, "mean_viol": None, "mean_dp": None}
        else:
            pair_all = self.pair_all.finalize()
            pair_sp = self.pair_same_phase.finalize()

        if self.has_nonfinite_sweep:
            sweep_res = _SweepStatsAcc().finalize()
        else:
            sweep_res = self.sweep.finalize()

        has_nonfinite_any = bool(
            self.has_nonfinite_dyn
            or self.has_nonfinite_hydro
            or self.has_nonfinite_pair
            or self.has_nonfinite_sweep
        )
        low_sample_warning = bool(
            int(n_unique_px) < int(min_unique_px) or int(n_unique_dyn_px) < int(min_unique_px)
        )
        pos_rate = dyn["pos_rate"]
        if self.has_nonfinite_dyn:
            status = "indeterminate_nonfinite_predictions"
        elif low_sample_warning:
            status = "indeterminate_low_sample"
        elif (
            n_eval_obs_px == 0
            or n_pos_px == 0
            or (pos_rate is not None and float(pos_rate) == 0.0)
        ):
            status = "indeterminate_zero_optical_positives"
        else:
            status = "evaluable_proxy"

        return {
            "n_unique_px": int(n_unique_px),
            "n_unique_dyn_px": int(n_unique_dyn_px),
            "n_eval_obs_px": n_eval_obs_px,
            "has_nonfinite_preds": has_nonfinite_any,
            "n_nonfinite_px": int(self.n_nonfinite_px),
            "low_sample_warning": low_sample_warning,
            "penetration_inference_status": status,
            "stratum_status": status,
            "covariates": {
                "mean_vh_db": mean_vh_db,
                "mean_vh_minus_vv_db": mean_vh_minus_vv_db,
                "mean_ndvi_med": mean_ndvi_med,
                "deseasonalized_radar_tide_slope": radar_tide_slope,
            },
            "radar_tide_slope": radar_tide_slope,
            "dynamic": dyn,
            "hydro": hydro,
            "real_pairs": {
                "all": {
                    "n_pair_obs_px": int(pair_all["n_px"]),
                    "mvr": pair_all["mvr"],
                    "mean_viol": pair_all["mean_viol"],
                    "mean_dp": pair_all["mean_dp"],
                },
                "same_phase": {
                    "n_pair_obs_px": int(pair_sp["n_px"]),
                    "mvr": pair_sp["mvr"],
                    "mean_viol": pair_sp["mean_viol"],
                    "mean_dp": pair_sp["mean_dp"],
                },
            },
            "tide_sweep": sweep_res,
        }

def _plan_sweep_scenes(
    ds_single: TidalInundationDataset,
    max_sweep_patches_per_site: Optional[int],
    *,
    allowed_scene_ids_by_site: Optional[Dict[str, set]] = None,
) -> Tuple[Dict[Tuple[str, Tuple[int, int]], str], Dict[str, int]]:
    target_scene_plan: Dict[Tuple[str, Tuple[int, int]], str] = {}
    patch_limit_by_site: Dict[str, int] = {}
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
            patch_limit_by_site[sname] = 0
            continue
        s1_idx = list(hnd["s1_indices"])
        if allowed_scene_ids_by_site is not None and sname in allowed_scene_ids_by_site:
            allowed_sids = allowed_scene_ids_by_site[sname]
            s1_idx = [idx for idx in s1_idx if str(hnd["scene_ids"][idx]) in allowed_sids]
        if not s1_idx:
            patch_limit_by_site[sname] = 0
            continue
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
        n_target = (
            len(plist)
            if max_sweep_patches_per_site is None
            else min(len(plist), int(max_sweep_patches_per_site))
        )
        patch_limit_by_site[sname] = n_target
        if n_scenes >= n_target and n_target > 1:
            spread_pos = np.round(np.linspace(0, n_scenes - 1, n_target)).astype(int).tolist()
        else:
            spread_pos = [k % n_scenes for k in range(n_target)]
        for k, pyx in enumerate(plist):
            pos = spread_pos[k] if k < n_target else (k % n_scenes)
            target_scene_plan[(sname, pyx)] = scene_names[int(pos)]

    return target_scene_plan, patch_limit_by_site

@torch.no_grad()
def evaluate_run_canopy_diagnostics(
    run_info: Dict[str, Any],
    *,
    split: str,
    device: torch.device,
    eval_sites: Optional[Sequence[str]] = None,
    site_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    eval_seed: int = 42,
    eval_batch_size: int = 4,
    mvr_eps: float = 0.01,
    min_unique_px: int = MIN_UNIQUE_PX_DEFAULT,
    max_sweep_patches_per_site: Optional[int] = None,
    amp_enabled: Optional[bool] = None,
    force_drop_s2: bool = False,
) -> Dict[str, Any]:
    if split not in VALID_DIAG_SPLITS:
        raise ValueError(f"Unsupported split={split!r}; expected one of {VALID_DIAG_SPLITS}")

    model: nn.Module = run_info["model"]
    model.eval()
    processed_dir = Path(run_info["processed_dir"])
    stats = run_info["stats"]
    s2_qc_filter = str(run_info["s2_qc_filter"])
    need_raw_s1_db = bool(run_info["include_raw_s1_db"])
    include_s2_ref = bool(getattr(model, "supports_s2_ref", False))
    eff_force_drop_s2 = bool(force_drop_s2) if include_s2_ref else False

    if split == "loso_test":
        explicit_offshore = run_info.get("use_offshore_explicit")
        if (
            (str(run_info["protocol"]).lower() != "loso")
            or (run_info.get("ckpt_protocol") is not None and str(run_info["ckpt_protocol"]).lower() != "loso")
            or (explicit_offshore is not True)
            or (not bool(run_info["use_offshore_default"]))
        ):
            raise ValueError(
                f"LOSO provenance guard blocked: run_dir={run_info['run_dir']} has "
                f"protocol={run_info['protocol']!r}, use_offshore_explicit={explicit_offshore!r}, "
                f"use_offshore_tide={run_info['use_offshore_default']!r}; "
                "official `loso_test` strictly requires protocol='loso' AND explicit use_offshore_tide=True."
            )
        if not run_info["target_site"]:
            raise ValueError(
                f"LOSO provenance guard blocked: run_dir={run_info['run_dir']} lacks a checkpoint-locked `target_site`."
            )
        use_offshore_tide = True
        exp_target_key = os.path.normcase(str((processed_dir / str(run_info["target_site"])).resolve()))
        if eval_sites is not None:
            resolved_sites = [str(s) for s in eval_sites]
            got_keys = {os.path.normcase(str((processed_dir / s).resolve())) for s in resolved_sites}
            if len(resolved_sites) != 1 or got_keys != {exp_target_key}:
                raise ValueError(
                    f"LOSO provenance guard blocked: eval_sites={resolved_sites} do not match "
                    f"checkpoint locked target_site={run_info['target_site']!r}."
                )
        else:
            resolved_sites = [str(run_info["target_site"])]
        train_keys = {os.path.normcase(str((processed_dir / s).resolve())) for s in run_info["train_sites"]}
        eval_keys = {os.path.normcase(str((processed_dir / s).resolve())) for s in resolved_sites}
        if train_keys.intersection(eval_keys):
            raise ValueError(
                f"LOSO leakage guard blocked: target eval_sites={resolved_sites} overlap "
                f"checkpoint train_sites={run_info['train_sites']}."
            )
    else:
        use_offshore_tide = bool(run_info["use_offshore_default"])
        if eval_sites is not None:
            resolved_sites = [str(s) for s in eval_sites]
        else:
            resolved_sites = list(run_info["train_sites"])
        if not resolved_sites:
            raise ValueError(f"No eval_sites resolved for run_dir={run_info['run_dir']}")

    is_static_only = bool(getattr(model, "is_static_only", False))
    if is_static_only:
        use_amp = False
    elif amp_enabled is None:
        use_amp = bool(run_info["is_deep_model"]) and device.type in ("cuda", "xpu")
    else:
        use_amp = bool(amp_enabled) and bool(run_info["is_deep_model"]) and device.type in ("cuda", "xpu")

    if site_cache is None:
        site_cache = build_site_stratification_cache(
            processed_dir,
            resolved_sites,
            split=split,
            use_offshore_tide=use_offshore_tide,
            s2_qc_filter=s2_qc_filter,
        )
    else:
        exp_pdir = os.path.normcase(str(processed_dir.resolve()))
        for sname in resolved_sites:
            if sname not in site_cache:
                raise ValueError(f"Caller-supplied site_cache missing site {sname!r}.")
            entry = site_cache[sname]
            prov = entry.get("cache_provenance")
            if not isinstance(prov, dict):
                raise ValueError(f"Caller-supplied site_cache[{sname!r}] missing cache_provenance.")
            exp_site = os.path.normcase(str((processed_dir / sname).resolve()))
            if (
                prov.get("processed_dir") != exp_pdir
                or prov.get("site") != exp_site
                or prov.get("split") != str(split)
                or bool(prov.get("use_offshore_tide")) != bool(use_offshore_tide)
                or str(prov.get("s2_qc_filter")) != str(s2_qc_filter)
            ):
                raise ValueError(
                    f"Stratification cache provenance mismatch for site={sname!r}: "
                    f"got {prov}, expected split={split!r}, offshore={use_offshore_tide}, qc={s2_qc_filter!r}."
                )
            if split == "loso_test":
                ax_keys = list((entry.get("axis_maps") or {}).keys()) + list((entry.get("axis_labels") or {}).keys())
                if bool(prov.get("has_optical_axes", False)) or any(str(k).startswith("optical_") for k in ax_keys):
                    raise ValueError(
                        f"LOSO guard blocked: caller-supplied site_cache[{sname!r}] contains optical axes."
                    )

    ds_stack = TidalInundationDataset(
        processed_dir,
        resolved_sites,
        split=split,
        mode="temporal_stack",
        s2_qc_filter=s2_qc_filter,
        include_static_canopy_prior=False,
        use_offshore_tide=use_offshore_tide,
        stats=stats,
        temporal_stack_len=int(run_info["eval_stack_len"]),
        train_stack_sampling="deterministic",
        include_raw_s1_db=need_raw_s1_db,
        include_s2_ref=include_s2_ref,
        force_drop_s2=eff_force_drop_s2,
        seed=int(eval_seed),
    )
    ds_single = TidalInundationDataset(
        processed_dir,
        resolved_sites,
        split=split,
        mode="single_frame",
        s2_qc_filter=s2_qc_filter,
        include_static_canopy_prior=False,
        use_offshore_tide=use_offshore_tide,
        stats=stats,
        include_raw_s1_db=need_raw_s1_db,
        include_s2_ref=include_s2_ref,
        force_drop_s2=eff_force_drop_s2,
        seed=int(eval_seed),
    )
    ds_mono = TidalInundationDataset(
        processed_dir,
        resolved_sites,
        split=split,
        mode="mono_pair",
        s2_qc_filter=s2_qc_filter,
        include_static_canopy_prior=False,
        use_offshore_tide=use_offshore_tide,
        stats=stats,
        mono_min_delta_h_m=float(run_info["mono_min_delta_h_m"]),
        max_mono_pairs_per_patch=run_info["max_mono_pairs_per_patch"],
        include_raw_s1_db=need_raw_s1_db,
        include_s2_ref=include_s2_ref,
        force_drop_s2=eff_force_drop_s2,
        seed=int(eval_seed),
    )

    dl_stack = create_tidal_dataloader(
        ds_stack, batch_size=int(eval_batch_size), shuffle=False, num_workers=0, pin_memory=False
    )
    dl_single = create_tidal_dataloader(
        ds_single, batch_size=int(eval_batch_size), shuffle=False, num_workers=0, pin_memory=False
    )
    dl_mono = (
        create_tidal_dataloader(
            ds_mono, batch_size=int(eval_batch_size), shuffle=False, num_workers=0, pin_memory=False
        )
        if len(ds_mono) > 0
        else None
    )

    indep_idx_map: Dict[str, List[int]] = {
        sname: list(site_cache[sname].get("indep_eval_indices") or [])
        for sname in resolved_sites
    }
    indep_scene_ids_map: Dict[str, set] = {
        sname: set(site_cache[sname].get("indep_eval_scene_ids") or set())
        for sname in resolved_sites
    }
    indep_differs_from_main = any(
        set(indep_idx_map[s]) != set(site_cache[s].get("split_s1_indices") or [])
        for s in resolved_sites
    )

    ds_stack_indep: Optional[TidalInundationDataset] = None
    dl_stack_indep: Any = None
    ds_mono_indep: Optional[TidalInundationDataset] = None
    dl_mono_indep: Any = None
    if indep_differs_from_main:
        ds_stack_indep = TidalInundationDataset(
            processed_dir,
            resolved_sites,
            split=split,
            mode="temporal_stack",
            s2_qc_filter=s2_qc_filter,
            include_static_canopy_prior=False,
            use_offshore_tide=use_offshore_tide,
            stats=stats,
            temporal_stack_len=int(run_info["eval_stack_len"]),
            train_stack_sampling="deterministic",
            include_raw_s1_db=need_raw_s1_db,
            include_s2_ref=include_s2_ref,
            force_drop_s2=eff_force_drop_s2,
            allowed_s1_indices_by_site=indep_idx_map,
            seed=int(eval_seed),
        )
        dl_stack_indep = create_tidal_dataloader(
            ds_stack_indep, batch_size=int(eval_batch_size), shuffle=False, num_workers=0, pin_memory=False
        )
        ds_mono_indep = TidalInundationDataset(
            processed_dir,
            resolved_sites,
            split=split,
            mode="mono_pair",
            s2_qc_filter=s2_qc_filter,
            include_static_canopy_prior=False,
            use_offshore_tide=use_offshore_tide,
            stats=stats,
            mono_min_delta_h_m=float(run_info["mono_min_delta_h_m"]),
            max_mono_pairs_per_patch=run_info["max_mono_pairs_per_patch"],
            include_raw_s1_db=need_raw_s1_db,
            include_s2_ref=include_s2_ref,
            force_drop_s2=eff_force_drop_s2,
            allowed_s1_indices_by_site=indep_idx_map,
            seed=int(eval_seed),
        )
        dl_mono_indep = (
            create_tidal_dataloader(
                ds_mono_indep, batch_size=int(eval_batch_size), shuffle=False, num_workers=0, pin_memory=False
            )
            if len(ds_mono_indep) > 0
            else None
        )

    first_site = site_cache[resolved_sites[0]]
    axis_order: List[str] = list(first_site["axis_labels"].keys())
    axis_labels_map: Dict[str, Tuple[str, ...]] = {
        ax: tuple(first_site["axis_labels"][ax]) for ax in axis_order
    }
    indep_axis_order: List[str] = list((first_site.get("indep_axis_labels") or {}).keys())
    indep_axis_labels_map: Dict[str, Tuple[str, ...]] = {
        ax: tuple(first_site["indep_axis_labels"][ax]) for ax in indep_axis_order
    }

    single_site_mode = len(resolved_sites) == 1
    pooled_accs: Dict[str, Dict[str, _StratumAcc]] = {
        ax: {lbl: _StratumAcc() for lbl in axis_labels_map[ax]} for ax in axis_order
    }
    if single_site_mode:
        site_accs: Dict[str, Dict[str, Dict[str, _StratumAcc]]] = {resolved_sites[0]: pooled_accs}
    else:
        site_accs = {
            sname: {ax: {lbl: _StratumAcc() for lbl in axis_labels_map[ax]} for ax in axis_order}
            for sname in resolved_sites
        }
    pooled_indep_accs: Dict[str, Dict[str, _StratumAcc]] = {
        ax: {lbl: _StratumAcc() for lbl in indep_axis_labels_map[ax]} for ax in indep_axis_order
    }
    if single_site_mode:
        site_indep_accs: Dict[str, Dict[str, Dict[str, _StratumAcc]]] = {
            resolved_sites[0]: pooled_indep_accs
        }
    else:
        site_indep_accs = {
            sname: {ax: {lbl: _StratumAcc() for lbl in indep_axis_labels_map[ax]} for ax in indep_axis_order}
            for sname in resolved_sites
        }
    site_scope_accs: Dict[str, Dict[str, _StratumAcc]] = {
        sname: {sc: _StratumAcc() for sc in SITE_SCOPE_LABELS} for sname in resolved_sites
    }
    has_any_dyn_valid_by_site: Dict[str, np.ndarray] = {
        sname: np.zeros((site_cache[sname]["height"], site_cache[sname]["width"]), dtype=bool)
        for sname in resolved_sites
    }
    has_any_dyn_valid_indep_by_site: Dict[str, np.ndarray] = {
        sname: np.zeros((site_cache[sname]["height"], site_cache[sname]["width"]), dtype=bool)
        for sname in resolved_sites
    }

    for batch in dl_stack:
        if not batch:
            continue
        fv_any = batch["frame_valid"].cpu().numpy().astype(bool).any(axis=1)
        if not fv_any.any():
            continue
        outputs = _forward_batch(model, batch, device, amp_enabled=use_amp)
        hydro_logits_np = outputs["hydro_logits"].squeeze(1).float().cpu().numpy()
        hydro_pred = torch.sigmoid(outputs["hydro_logits"].squeeze(1).float()).cpu().numpy()
        hydro_pred = np.where(np.isfinite(hydro_logits_np), hydro_pred, np.nan)
        hydro_gt = batch["hydro_obs_target"].cpu().numpy()
        hydro_val = batch["hydro_obs_valid"].cpu().numpy().astype(bool)
        metas = batch["meta"]

        for bi in range(hydro_pred.shape[0]):
            if not bool(fv_any[bi]):
                continue
            hv = hydro_val[bi]
            if not hv.any():
                continue
            sname = str(metas[bi]["site"])
            y0, x0 = int(metas[bi]["patch_yx"][0]), int(metas[bi]["patch_yx"][1])
            sc = site_cache[sname]
            ps = sc["patch_size"]
            y1, x1 = y0 + ps, x0 + ps
            hp = hydro_pred[bi]
            hg = hydro_gt[bi]

            for ax in axis_order:
                bmap_p = sc["axis_maps"][ax][y0:y1, x0:x1]
                for bid, lbl in enumerate(axis_labels_map[ax]):
                    m = hv & (bmap_p == bid)
                    if m.any():
                        pooled_accs[ax][lbl].update_hydro(hp, hg, m)
                        if not single_site_mode:
                            site_accs[sname][ax][lbl].update_hydro(hp, hg, m)

            if indep_axis_order and (not indep_differs_from_main):
                for ax in indep_axis_order:
                    bmap_p = sc["indep_axis_maps"][ax][y0:y1, x0:x1]
                    for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                        m = hv & (bmap_p == bid)
                        if m.any():
                            pooled_indep_accs[ax][lbl].update_hydro(hp, hg, m)
                            if not single_site_mode:
                                site_indep_accs[sname][ax][lbl].update_hydro(hp, hg, m)

            for sc_lbl in SITE_SCOPE_LABELS:
                sm_p = sc["site_scope_masks"][sc_lbl][y0:y1, x0:x1]
                m = hv & sm_p
                if m.any():
                    site_scope_accs[sname][sc_lbl].update_hydro(hp, hg, m)

    if indep_differs_from_main and indep_axis_order and dl_stack_indep is not None:
        for batch in dl_stack_indep:
            if not batch:
                continue
            fv_any = batch["frame_valid"].cpu().numpy().astype(bool).any(axis=1)
            if not fv_any.any():
                continue
            outputs = _forward_batch(model, batch, device, amp_enabled=use_amp)
            hydro_logits_np = outputs["hydro_logits"].squeeze(1).float().cpu().numpy()
            hydro_pred = torch.sigmoid(outputs["hydro_logits"].squeeze(1).float()).cpu().numpy()
            hydro_pred = np.where(np.isfinite(hydro_logits_np), hydro_pred, np.nan)
            hydro_gt = batch["hydro_obs_target"].cpu().numpy()
            hydro_val = batch["hydro_obs_valid"].cpu().numpy().astype(bool)
            metas = batch["meta"]

            for bi in range(hydro_pred.shape[0]):
                if not bool(fv_any[bi]):
                    continue
                hv = hydro_val[bi]
                if not hv.any():
                    continue
                sname = str(metas[bi]["site"])
                y0, x0 = int(metas[bi]["patch_yx"][0]), int(metas[bi]["patch_yx"][1])
                sc = site_cache[sname]
                ps = sc["patch_size"]
                y1, x1 = y0 + ps, x0 + ps
                hp = hydro_pred[bi]
                hg = hydro_gt[bi]

                for ax in indep_axis_order:
                    bmap_p = sc["indep_axis_maps"][ax][y0:y1, x0:x1]
                    for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                        m = hv & (bmap_p == bid)
                        if m.any():
                            pooled_indep_accs[ax][lbl].update_hydro(hp, hg, m)
                            if not single_site_mode:
                                site_indep_accs[sname][ax][lbl].update_hydro(hp, hg, m)

    target_scene_plan, patch_limit_by_site = _plan_sweep_scenes(
        ds_single, max_sweep_patches_per_site
    )
    if indep_differs_from_main and indep_axis_order:
        indep_target_scene_plan, indep_patch_limit_by_site = _plan_sweep_scenes(
            ds_single, max_sweep_patches_per_site, allowed_scene_ids_by_site=indep_scene_ids_map
        )
    else:
        indep_target_scene_plan = target_scene_plan
        indep_patch_limit_by_site = patch_limit_by_site

    astro_ref_by_site = ds_single.get_astro_ref_by_site()
    tide_stats = ds_single.tide_stats
    h_mean = float(tide_stats["h_mean"])
    h_std = float(tide_stats["h_std"])
    dh_dt_std = float(tide_stats["dh_dt_std"])

    sweep_seen_patches: Dict[str, set] = {}
    sweep_scenes_by_site: Dict[str, set] = {}
    fallback_sweep_items: Dict[Tuple[str, Tuple[int, int]], Tuple[Any, ...]] = {}
    n_sweep_patches_total = 0
    sweep_evaluated_items: List[Tuple[str, int, int, str]] = []

    indep_sweep_seen_patches: Dict[str, set] = {}
    indep_fallback_sweep_items: Dict[Tuple[str, Tuple[int, int]], Tuple[Any, ...]] = {}
    indep_sweep_evaluated_items: List[Tuple[str, int, int, str]] = []
    static_patch_prob_cache: Dict[Tuple[str, Tuple[int, int]], np.ndarray] = {}

    def _run_sweep_item(
        sname: str,
        patch_yx: Tuple[int, int],
        scene_id: str,
        s1_item: torch.Tensor,
        s1_val_item: np.ndarray,
        s1_raw_item: Optional[torch.Tensor],
        s2_ref_item: Optional[Dict[str, torch.Tensor]],
        dh_scene: float,
        eval_m: np.ndarray,
        *,
        update_main: bool = True,
        update_indep: bool = False,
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
        ts_np, _ = encode_tide_state(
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
        sw_kwargs.update(_repeat_s2_ref_item(s2_ref_item, 3, device))

        with autocast_context(device, enabled=use_amp):
            out_sw = model(s1_rep, tide_rep, frame_valid=fv_rep, tide_valid=tv_rep, **sw_kwargs)
        logits_sw_np = out_sw["inund_logits"].float().cpu().numpy()[:, 0]
        p_sw = torch.sigmoid(out_sw["inund_logits"].float()).cpu().numpy()[:, 0]
        p_sw = np.where(np.isfinite(logits_sw_np), p_sw, np.nan)

        sc = site_cache[sname]
        y0, x0 = patch_yx
        ps = sc["patch_size"]
        y1, x1 = y0 + ps, x0 + ps

        if update_main:
            for ax in axis_order:
                bmap_p = sc["axis_maps"][ax][y0:y1, x0:x1]
                for bid, lbl in enumerate(axis_labels_map[ax]):
                    m = eval_m & (bmap_p == bid)
                    if m.any():
                        pooled_accs[ax][lbl].update_sweep(p_sw[0], p_sw[1], p_sw[2], m, eps=mvr_eps)
                        if not single_site_mode:
                            site_accs[sname][ax][lbl].update_sweep(
                                p_sw[0], p_sw[1], p_sw[2], m, eps=mvr_eps
                            )

            for sc_lbl in SITE_SCOPE_LABELS:
                sm_p = sc["site_scope_masks"][sc_lbl][y0:y1, x0:x1]
                m = eval_m & sm_p
                if m.any():
                    site_scope_accs[sname][sc_lbl].update_sweep(
                        p_sw[0], p_sw[1], p_sw[2], m, eps=mvr_eps
                    )

            n_sweep_patches_total += 1
            sweep_evaluated_items.append((sname, int(patch_yx[0]), int(patch_yx[1]), str(scene_id)))
            if scene_id:
                sweep_scenes_by_site.setdefault(sname, set()).add(scene_id)

        if update_indep and indep_axis_order and scene_id in (sc.get("indep_eval_scene_ids") or set()):
            for ax in indep_axis_order:
                bmap_p = sc["indep_axis_maps"][ax][y0:y1, x0:x1]
                for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                    m = eval_m & (bmap_p == bid)
                    if m.any():
                        pooled_indep_accs[ax][lbl].update_sweep(
                            p_sw[0], p_sw[1], p_sw[2], m, eps=mvr_eps
                        )
                        if not single_site_mode:
                            site_indep_accs[sname][ax][lbl].update_sweep(
                                p_sw[0], p_sw[1], p_sw[2], m, eps=mvr_eps
                            )
            indep_sweep_evaluated_items.append(
                (sname, int(patch_yx[0]), int(patch_yx[1]), str(scene_id))
            )

    for batch in dl_single:
        if not batch:
            continue
        tgts = batch["inund_target"].cpu().numpy()
        fv = batch["frame_valid"].cpu().numpy().astype(bool)
        tv = batch["tide_valid"].cpu().numpy().astype(bool) if "tide_valid" in batch else fv
        iv = batch["inund_valid"].cpu().numpy().astype(bool) & fv[:, :, None, None]

        s1_b = batch["s1"]
        s1_raw_b = batch.get("s1_raw_db")
        s1_val_b = batch["s1_valid"].cpu().numpy().astype(bool)
        cc_b = batch["coastal_conn"].cpu().numpy().astype(bool)
        h_b = batch["h_eff_m"].cpu().numpy() if "h_eff_m" in batch else None
        dh_b = batch["dh_dt_mh"].cpu().numpy() if "dh_dt_mh" in batch else None
        metas = batch["meta"]

        if is_static_only:
            b_sz, t_sz, h_px, w_px = tgts.shape
            probs = np.zeros((b_sz, t_sz, h_px, w_px), dtype=np.float32)
            for bi in range(b_sz):
                if not bool(fv[bi, 0]) or not iv[bi, 0].any():
                    continue
                meta_bi = metas[bi]
                sname_bi = str(meta_bi["site"])
                pyx_bi = (int(meta_bi["patch_yx"][0]), int(meta_bi["patch_yx"][1]))
                ckey = (sname_bi, pyx_bi)
                p_2d = static_patch_prob_cache.get(ckey)
                if p_2d is None:
                    sub_b: Dict[str, Any] = {
                        "s1": batch["s1"][bi : bi + 1, :1],
                        "tide_state": batch["tide_state"][bi : bi + 1, :1],
                        "frame_valid": torch.ones((1, 1), dtype=torch.bool),
                        "tide_valid": torch.ones((1, 1), dtype=torch.bool),
                    }
                    for sk in ("s2_ref", "s2_valid", "s2_tide_state", "s2_tide_valid", "s2_present"):
                        if sk in batch and batch[sk] is not None:
                            sub_b[sk] = batch[sk][bi : bi + 1]
                    out_st = _forward_batch(model, sub_b, device, amp_enabled=False)
                    l_st = out_st["inund_logits"][0, 0].float().cpu().numpy()
                    p_st = torch.sigmoid(out_st["inund_logits"][0, 0].float()).cpu().numpy()
                    p_2d = np.where(np.isfinite(l_st), p_st, np.nan).astype(np.float32, copy=False)
                    static_patch_prob_cache[ckey] = p_2d
                probs[bi, 0] = p_2d
        else:
            outputs = _forward_batch(model, batch, device, amp_enabled=use_amp)
            inund_logits_np = outputs["inund_logits"].float().cpu().numpy()
            probs = torch.sigmoid(outputs["inund_logits"].float()).cpu().numpy()
            probs = np.where(np.isfinite(inund_logits_np), probs, np.nan)

        for bi in range(probs.shape[0]):
            if not bool(fv[bi, 0]):
                continue
            meta = metas[bi]
            sname = str(meta["site"])
            patch_yx = (int(meta["patch_yx"][0]), int(meta["patch_yx"][1]))
            y0, x0 = patch_yx
            sc = site_cache[sname]
            ps = sc["patch_size"]
            grid_w = int(sc["width"])
            y1, x1 = y0 + ps, x0 + ps
            scene_ids_m = meta.get("scene_ids")
            scene_id = str(scene_ids_m[0]) if (scene_ids_m and len(scene_ids_m) > 0) else ""
            donor_ids_m = meta.get("donor_scene_ids")
            donor_id = donor_ids_m[0] if (donor_ids_m and len(donor_ids_m) > 0) else None
            h_scene = (
                float(h_b[bi, 0])
                if (h_b is not None and bool(tv[bi, 0]) and math.isfinite(float(h_b[bi, 0])))
                else math.nan
            )
            in_indep_eval = bool(scene_id in (sc.get("indep_eval_scene_ids") or set()))

            vb = iv[bi, 0]
            if vb.any():
                has_any_dyn_valid_by_site[sname][y0:y1, x0:x1] |= vb
                pb = probs[bi, 0]
                yb = tgts[bi, 0]
                for ax in axis_order:
                    bmap_p = sc["axis_maps"][ax][y0:y1, x0:x1]
                    for bid, lbl in enumerate(axis_labels_map[ax]):
                        m = vb & (bmap_p == bid)
                        if m.any():
                            pooled_accs[ax][lbl].update_dynamic(
                                pb,
                                yb,
                                m,
                                site=sname,
                                patch_yx=patch_yx,
                                scene_id=scene_id,
                                donor_scene_id=donor_id,
                                h_val=h_scene,
                                grid_width=grid_w,
                            )
                            if not single_site_mode:
                                site_accs[sname][ax][lbl].update_dynamic(
                                    pb,
                                    yb,
                                    m,
                                    site=sname,
                                    patch_yx=patch_yx,
                                    scene_id=scene_id,
                                    donor_scene_id=donor_id,
                                    h_val=h_scene,
                                    grid_width=grid_w,
                                )
                if indep_axis_order and in_indep_eval:
                    has_any_dyn_valid_indep_by_site[sname][y0:y1, x0:x1] |= vb
                    for ax in indep_axis_order:
                        bmap_p = sc["indep_axis_maps"][ax][y0:y1, x0:x1]
                        for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                            m = vb & (bmap_p == bid)
                            if m.any():
                                pooled_indep_accs[ax][lbl].update_dynamic(
                                    pb,
                                    yb,
                                    m,
                                    site=sname,
                                    patch_yx=patch_yx,
                                    scene_id=scene_id,
                                    donor_scene_id=donor_id,
                                    h_val=h_scene,
                                    grid_width=grid_w,
                                )
                                if not single_site_mode:
                                    site_indep_accs[sname][ax][lbl].update_dynamic(
                                        pb,
                                        yb,
                                        m,
                                        site=sname,
                                        patch_yx=patch_yx,
                                        scene_id=scene_id,
                                        donor_scene_id=donor_id,
                                        h_val=h_scene,
                                        grid_width=grid_w,
                                    )
                for sc_lbl in SITE_SCOPE_LABELS:
                    sm_p = sc["site_scope_masks"][sc_lbl][y0:y1, x0:x1]
                    m = vb & sm_p
                    if m.any():
                        site_scope_accs[sname][sc_lbl].update_dynamic(
                            pb,
                            yb,
                            m,
                            site=sname,
                            patch_yx=patch_yx,
                            scene_id=scene_id,
                            donor_scene_id=donor_id,
                            h_val=h_scene,
                            grid_width=grid_w,
                        )

            eval_m = s1_val_b[bi, 0] & cc_b[bi]
            plan_key = (sname, patch_yx)

            limit = patch_limit_by_site.get(sname, 0)
            seen = sweep_seen_patches.setdefault(sname, set())
            want_main = limit > 0 and len(seen) < limit and (patch_yx not in seen)

            indep_limit = indep_patch_limit_by_site.get(sname, 0) if (indep_differs_from_main and indep_axis_order) else 0
            indep_seen = indep_sweep_seen_patches.setdefault(sname, set())
            want_indep = (
                indep_differs_from_main
                and bool(indep_axis_order)
                and in_indep_eval
                and indep_limit > 0
                and len(indep_seen) < indep_limit
                and (patch_yx not in indep_seen)
            )

            if not (want_main or want_indep):
                continue

            if not eval_m.any():
                if want_main and target_scene_plan.get(plan_key) == scene_id:
                    target_scene_plan.pop(plan_key, None)
                if want_indep and indep_target_scene_plan.get(plan_key) == scene_id:
                    indep_target_scene_plan.pop(plan_key, None)
                continue

            dh_scene = 0.0
            if dh_b is not None:
                dv = float(dh_b[bi, 0])
                if np.isfinite(dv):
                    dh_scene = dv
            s1_raw_item = s1_raw_b[bi : bi + 1, :1] if s1_raw_b is not None else None
            s2_ref_item = _slice_s2_ref_item(model, batch, bi, clone=False)

            run_main_now = False
            if want_main:
                planned = target_scene_plan.get(plan_key)
                if planned is not None and scene_id != planned:
                    if plan_key not in fallback_sweep_items:
                        fallback_sweep_items[plan_key] = (
                            sname,
                            patch_yx,
                            scene_id,
                            s1_b[bi : bi + 1, :1].clone(),
                            s1_val_b[bi, 0].copy(),
                            s1_raw_item.clone() if s1_raw_item is not None else None,
                            _slice_s2_ref_item(model, batch, bi, clone=True),
                            dh_scene,
                            eval_m.copy(),
                        )
                else:
                    run_main_now = True

            run_indep_now = False
            if want_indep:
                planned_ind = indep_target_scene_plan.get(plan_key)
                if planned_ind is not None and scene_id != planned_ind:
                    if plan_key not in indep_fallback_sweep_items:
                        indep_fallback_sweep_items[plan_key] = (
                            sname,
                            patch_yx,
                            scene_id,
                            s1_b[bi : bi + 1, :1].clone(),
                            s1_val_b[bi, 0].copy(),
                            s1_raw_item.clone() if s1_raw_item is not None else None,
                            _slice_s2_ref_item(model, batch, bi, clone=True),
                            dh_scene,
                            eval_m.copy(),
                        )
                else:
                    run_indep_now = True

            if run_main_now or run_indep_now:
                if run_main_now:
                    seen.add(patch_yx)
                    fallback_sweep_items.pop(plan_key, None)
                if run_indep_now:
                    indep_seen.add(patch_yx)
                    indep_fallback_sweep_items.pop(plan_key, None)
                do_indep_here = bool(
                    run_indep_now or ((not indep_differs_from_main) and bool(indep_axis_order) and run_main_now)
                )
                _run_sweep_item(
                    sname,
                    patch_yx,
                    scene_id,
                    s1_b[bi : bi + 1, :1],
                    s1_val_b[bi, 0],
                    s1_raw_item,
                    s2_ref_item,
                    dh_scene,
                    eval_m,
                    update_main=run_main_now,
                    update_indep=do_indep_here,
                )

    for (sname, patch_yx), payload in fallback_sweep_items.items():
        limit = patch_limit_by_site.get(sname, 0)
        seen = sweep_seen_patches.setdefault(sname, set())
        if len(seen) >= limit or patch_yx in seen:
            continue
        seen.add(patch_yx)
        _run_sweep_item(
            *payload,
            update_main=True,
            update_indep=bool((not indep_differs_from_main) and bool(indep_axis_order)),
        )

    if indep_differs_from_main and indep_axis_order:
        for (sname, patch_yx), payload in indep_fallback_sweep_items.items():
            indep_limit = indep_patch_limit_by_site.get(sname, 0)
            indep_seen = indep_sweep_seen_patches.setdefault(sname, set())
            if len(indep_seen) >= indep_limit or patch_yx in indep_seen:
                continue
            indep_seen.add(patch_yx)
            _run_sweep_item(*payload, update_main=False, update_indep=True)

    if dl_mono is not None:
        for batch in dl_mono:
            if not batch:
                continue
            outputs = _forward_batch(model, batch, device, amp_enabled=use_amp)
            pair_logits_np = outputs["inund_logits"].float().cpu().numpy()
            probs = torch.sigmoid(outputs["inund_logits"].float()).cpu().numpy()
            probs = np.where(np.isfinite(pair_logits_np), probs, np.nan)
            p_low = probs[:, 0]
            p_high = probs[:, 1]
            s1_val = batch["s1_valid"].cpu().numpy().astype(bool)
            fv = batch["frame_valid"].cpu().numpy().astype(bool)
            cc = batch["coastal_conn"].cpu().numpy().astype(bool)
            mp_val = batch["mono_pair_valid"].cpu().numpy().astype(bool)
            mp_sp = batch["mono_same_phase"].cpu().numpy().astype(bool)
            metas = batch["meta"]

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

            for bi in range(probs.shape[0]):
                bm = base_mask[bi]
                if not bm.any():
                    continue
                sname = str(metas[bi]["site"])
                y0, x0 = int(metas[bi]["patch_yx"][0]), int(metas[bi]["patch_yx"][1])
                sc = site_cache[sname]
                ps = sc["patch_size"]
                y1, x1 = y0 + ps, x0 + ps
                sp_flag = bool(mp_sp[bi])

                for ax in axis_order:
                    bmap_p = sc["axis_maps"][ax][y0:y1, x0:x1]
                    for bid, lbl in enumerate(axis_labels_map[ax]):
                        m = bm & (bmap_p == bid)
                        if m.any():
                            pooled_accs[ax][lbl].update_pair(
                                p_low[bi], p_high[bi], m, same_phase=sp_flag, eps=mvr_eps
                            )
                            if not single_site_mode:
                                site_accs[sname][ax][lbl].update_pair(
                                    p_low[bi], p_high[bi], m, same_phase=sp_flag, eps=mvr_eps
                                )
                if indep_axis_order and (not indep_differs_from_main):
                    for ax in indep_axis_order:
                        bmap_p = sc["indep_axis_maps"][ax][y0:y1, x0:x1]
                        for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                            m = bm & (bmap_p == bid)
                            if m.any():
                                pooled_indep_accs[ax][lbl].update_pair(
                                    p_low[bi], p_high[bi], m, same_phase=sp_flag, eps=mvr_eps
                                )
                                if not single_site_mode:
                                    site_indep_accs[sname][ax][lbl].update_pair(
                                        p_low[bi], p_high[bi], m, same_phase=sp_flag, eps=mvr_eps
                                    )
                for sc_lbl in SITE_SCOPE_LABELS:
                    sm_p = sc["site_scope_masks"][sc_lbl][y0:y1, x0:x1]
                    m = bm & sm_p
                    if m.any():
                        site_scope_accs[sname][sc_lbl].update_pair(
                            p_low[bi], p_high[bi], m, same_phase=sp_flag, eps=mvr_eps
                        )

    if indep_differs_from_main and indep_axis_order and dl_mono_indep is not None:
        for batch in dl_mono_indep:
            if not batch:
                continue
            outputs = _forward_batch(model, batch, device, amp_enabled=use_amp)
            pair_logits_np = outputs["inund_logits"].float().cpu().numpy()
            probs = torch.sigmoid(outputs["inund_logits"].float()).cpu().numpy()
            probs = np.where(np.isfinite(pair_logits_np), probs, np.nan)
            p_low = probs[:, 0]
            p_high = probs[:, 1]
            s1_val = batch["s1_valid"].cpu().numpy().astype(bool)
            fv = batch["frame_valid"].cpu().numpy().astype(bool)
            cc = batch["coastal_conn"].cpu().numpy().astype(bool)
            mp_val = batch["mono_pair_valid"].cpu().numpy().astype(bool)
            mp_sp = batch["mono_same_phase"].cpu().numpy().astype(bool)
            metas = batch["meta"]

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

            for bi in range(probs.shape[0]):
                bm = base_mask[bi]
                if not bm.any():
                    continue
                sname = str(metas[bi]["site"])
                y0, x0 = int(metas[bi]["patch_yx"][0]), int(metas[bi]["patch_yx"][1])
                sc = site_cache[sname]
                ps = sc["patch_size"]
                y1, x1 = y0 + ps, x0 + ps
                sp_flag = bool(mp_sp[bi])

                for ax in indep_axis_order:
                    bmap_p = sc["indep_axis_maps"][ax][y0:y1, x0:x1]
                    for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                        m = bm & (bmap_p == bid)
                        if m.any():
                            pooled_indep_accs[ax][lbl].update_pair(
                                p_low[bi], p_high[bi], m, same_phase=sp_flag, eps=mvr_eps
                            )
                            if not single_site_mode:
                                site_indep_accs[sname][ax][lbl].update_pair(
                                    p_low[bi], p_high[bi], m, same_phase=sp_flag, eps=mvr_eps
                                )

    def _pool_radar_tide_slope(
        stats_key: str, ax: str, lbl: str
    ) -> Dict[str, Any]:
        rh_chunks: List[np.ndarray] = []
        rvv_chunks: List[np.ndarray] = []
        rvh_chunks: List[np.ndarray] = []
        total_n = 0
        total_rank = 0
        for s in resolved_sites:
            st_meta = (site_cache[s].get(stats_key) or {}).get(ax, {}).get(lbl, {})
            rb = st_meta.get("radar_tide_residuals")
            if rb is None:
                continue
            rh_chunks.append(rb["r_h"])
            rvv_chunks.append(rb["r_vv"])
            rvh_chunks.append(rb["r_vh"])
            total_n += int(rb["n_frames"])
            total_rank += int(rb["rank_x"])
        if not rh_chunks:
            return compute_deseasonalized_radar_tide_slope(
                [], [], [], [], min_frames=RADAR_SLOPE_MIN_FRAMES
            )
        return _partial_slope_from_residuals(
            np.concatenate(rh_chunks),
            np.concatenate(rvv_chunks),
            np.concatenate(rvh_chunks),
            n_frames=total_n,
            df=int(total_n - total_rank - 1),
            min_frames=RADAR_SLOPE_MIN_FRAMES,
        )

    strata_per_site: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sname in resolved_sites:
        sc = site_cache[sname]
        dyn_seen = has_any_dyn_valid_by_site[sname]
        s_out: Dict[str, Dict[str, Any]] = {}
        for ax in axis_order:
            ax_out: Dict[str, Any] = {}
            bmap = sc["axis_maps"][ax]
            for bid, lbl in enumerate(axis_labels_map[ax]):
                st_meta = sc["stratum_spatial_stats"][ax][lbl]
                n_uniq_dyn = int(((bmap == bid) & dyn_seen).sum())
                ax_out[lbl] = site_accs[sname][ax][lbl].finalize(
                    n_unique_px=st_meta["n_unique_px"],
                    n_unique_dyn_px=n_uniq_dyn,
                    min_unique_px=min_unique_px,
                    mean_vh_db=st_meta["mean_vh_db"],
                    mean_vh_minus_vv_db=st_meta["mean_vh_minus_vv_db"],
                    mean_ndvi_med=st_meta["mean_ndvi_med"],
                    radar_tide_slope=st_meta.get("radar_tide_slope"),
                )
            s_out[ax] = ax_out
        strata_per_site[sname] = s_out

    if single_site_mode:
        strata_pooled = strata_per_site[resolved_sites[0]]
    else:
        strata_pooled: Dict[str, Dict[str, Any]] = {}
        for ax in axis_order:
            ax_out = {}
            for bid, lbl in enumerate(axis_labels_map[ax]):
                n_uniq_total = sum(
                    site_cache[s]["stratum_spatial_stats"][ax][lbl]["n_unique_px"]
                    for s in resolved_sites
                )
                n_uniq_dyn_total = sum(
                    int(((site_cache[s]["axis_maps"][ax] == bid) & has_any_dyn_valid_by_site[s]).sum())
                    for s in resolved_sites
                )
                n_rv = sum(
                    site_cache[s]["stratum_spatial_stats"][ax][lbl]["n_radar_valid_px"]
                    for s in resolved_sites
                )
                sum_vh = sum(
                    site_cache[s]["stratum_spatial_stats"][ax][lbl]["sum_vh_db"]
                    for s in resolved_sites
                )
                sum_xp = sum(
                    site_cache[s]["stratum_spatial_stats"][ax][lbl]["sum_vh_minus_vv_db"]
                    for s in resolved_sites
                )
                n_nv = sum(
                    site_cache[s]["stratum_spatial_stats"][ax][lbl]["n_ndvi_valid_px"]
                    for s in resolved_sites
                )
                sum_nv = sum(
                    site_cache[s]["stratum_spatial_stats"][ax][lbl]["sum_ndvi_med"]
                    for s in resolved_sites
                )
                ax_out[lbl] = pooled_accs[ax][lbl].finalize(
                    n_unique_px=n_uniq_total,
                    n_unique_dyn_px=n_uniq_dyn_total,
                    min_unique_px=min_unique_px,
                    mean_vh_db=(float(sum_vh / n_rv) if n_rv > 0 else None),
                    mean_vh_minus_vv_db=(float(sum_xp / n_rv) if n_rv > 0 else None),
                    mean_ndvi_med=(float(sum_nv / n_nv) if n_nv > 0 else None),
                    radar_tide_slope=_pool_radar_tide_slope("stratum_spatial_stats", ax, lbl),
                )
            strata_pooled[ax] = ax_out

    strata_per_site_indep: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sname in resolved_sites:
        sc = site_cache[sname]
        dyn_seen_ind = has_any_dyn_valid_indep_by_site[sname]
        s_out_ind: Dict[str, Dict[str, Any]] = {}
        for ax in indep_axis_order:
            ax_out_ind: Dict[str, Any] = {}
            bmap = sc["indep_axis_maps"][ax]
            for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                st_meta = sc["indep_stratum_spatial_stats"][ax][lbl]
                n_uniq_dyn = int(((bmap == bid) & dyn_seen_ind).sum())
                ax_out_ind[lbl] = site_indep_accs[sname][ax][lbl].finalize(
                    n_unique_px=st_meta["n_unique_px"],
                    n_unique_dyn_px=n_uniq_dyn,
                    min_unique_px=min_unique_px,
                    mean_vh_db=st_meta["mean_vh_db"],
                    mean_vh_minus_vv_db=st_meta["mean_vh_minus_vv_db"],
                    mean_ndvi_med=st_meta["mean_ndvi_med"],
                    radar_tide_slope=st_meta.get("radar_tide_slope"),
                )
            s_out_ind[ax] = ax_out_ind
        strata_per_site_indep[sname] = s_out_ind

    if single_site_mode:
        strata_pooled_indep = strata_per_site_indep[resolved_sites[0]]
    else:
        strata_pooled_indep: Dict[str, Dict[str, Any]] = {}
        for ax in indep_axis_order:
            ax_out_ind = {}
            for bid, lbl in enumerate(indep_axis_labels_map[ax]):
                n_uniq_total = sum(
                    site_cache[s]["indep_stratum_spatial_stats"][ax][lbl]["n_unique_px"]
                    for s in resolved_sites
                )
                n_uniq_dyn_total = sum(
                    int(((site_cache[s]["indep_axis_maps"][ax] == bid) & has_any_dyn_valid_indep_by_site[s]).sum())
                    for s in resolved_sites
                )
                n_rv = sum(
                    site_cache[s]["indep_stratum_spatial_stats"][ax][lbl]["n_radar_valid_px"]
                    for s in resolved_sites
                )
                sum_vh = sum(
                    site_cache[s]["indep_stratum_spatial_stats"][ax][lbl]["sum_vh_db"]
                    for s in resolved_sites
                )
                sum_xp = sum(
                    site_cache[s]["indep_stratum_spatial_stats"][ax][lbl]["sum_vh_minus_vv_db"]
                    for s in resolved_sites
                )
                ax_out_ind[lbl] = pooled_indep_accs[ax][lbl].finalize(
                    n_unique_px=n_uniq_total,
                    n_unique_dyn_px=n_uniq_dyn_total,
                    min_unique_px=min_unique_px,
                    mean_vh_db=(float(sum_vh / n_rv) if n_rv > 0 else None),
                    mean_vh_minus_vv_db=(float(sum_xp / n_rv) if n_rv > 0 else None),
                    radar_tide_slope=_pool_radar_tide_slope("indep_stratum_spatial_stats", ax, lbl),
                )
            strata_pooled_indep[ax] = ax_out_ind

    site_summary: Dict[str, Dict[str, Any]] = {}
    for sname in resolved_sites:
        sc = site_cache[sname]
        dyn_seen = has_any_dyn_valid_by_site[sname]
        scopes_out: Dict[str, Any] = {}
        for sc_lbl in SITE_SCOPE_LABELS:
            m_2d = sc["site_scope_masks"][sc_lbl]
            sp_st = sc["site_scope_spatial_stats"][sc_lbl]
            n_uniq_dyn = int((m_2d & dyn_seen).sum())
            scopes_out[sc_lbl] = site_scope_accs[sname][sc_lbl].finalize(
                n_unique_px=sp_st["n_unique_px"],
                n_unique_dyn_px=n_uniq_dyn,
                min_unique_px=min_unique_px,
                mean_vh_db=sp_st["mean_vh_db"],
                mean_vh_minus_vv_db=sp_st["mean_vh_minus_vv_db"],
                radar_tide_slope=sp_st.get("radar_tide_slope"),
            )
        site_summary[sname] = {
            "tidal_range_p05_p95_m": sc["covariate_summary"]["tidal_range_p05_p95_m"],
            "astro_p05_m": sc["covariate_summary"]["astro_p05_m"],
            "astro_p95_m": sc["covariate_summary"]["astro_p95_m"],
            "scopes": scopes_out,
        }

    def _digest_specs(specs: Sequence[Any]) -> str:
        payload = json.dumps(sorted(specs), separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(payload.encode("ascii")).hexdigest()

    def _pack_ds_specs(ds_obj: TidalInundationDataset, site_filter: Optional[str] = None) -> List[List[Any]]:
        out_specs: List[List[Any]] = []
        for sp in ds_obj.samples:
            sn = str(sp["site"])
            if site_filter is not None and sn != site_filter:
                continue
            yx = sp["patch_yx"]
            out_specs.append([sn, int(yx[0]), int(yx[1]), [int(fi) for fi in sp["frame_indices"]]])
        return out_specs

    def _pack_sweep_specs(
        items: Sequence[Tuple[str, int, int, str]], site_filter: Optional[str] = None
    ) -> List[List[Any]]:
        return [
            [sn, y0, x0, sid]
            for sn, y0, x0, sid in items
            if (site_filter is None or sn == site_filter)
        ]

    ds_stack_ind_ref = ds_stack_indep if ds_stack_indep is not None else ds_stack
    ds_mono_ind_ref = ds_mono_indep if ds_mono_indep is not None else ds_mono

    sample_fingerprints: Dict[str, Any] = {
        "pooled": {
            "stack": _digest_specs(_pack_ds_specs(ds_stack)),
            "single": _digest_specs(_pack_ds_specs(ds_single)),
            "mono": _digest_specs(_pack_ds_specs(ds_mono)),
            "sweep": _digest_specs(_pack_sweep_specs(sweep_evaluated_items)),
            "indep_stack": _digest_specs(_pack_ds_specs(ds_stack_ind_ref)),
            "indep_mono": _digest_specs(_pack_ds_specs(ds_mono_ind_ref)),
            "indep_sweep": _digest_specs(_pack_sweep_specs(indep_sweep_evaluated_items)),
        },
        "per_site": {
            sname: {
                "stack": _digest_specs(_pack_ds_specs(ds_stack, sname)),
                "single": _digest_specs(_pack_ds_specs(ds_single, sname)),
                "mono": _digest_specs(_pack_ds_specs(ds_mono, sname)),
                "sweep": _digest_specs(_pack_sweep_specs(sweep_evaluated_items, sname)),
                "indep_stack": _digest_specs(_pack_ds_specs(ds_stack_ind_ref, sname)),
                "indep_mono": _digest_specs(_pack_ds_specs(ds_mono_ind_ref, sname)),
                "indep_sweep": _digest_specs(_pack_sweep_specs(indep_sweep_evaluated_items, sname)),
            }
            for sname in resolved_sites
        },
    }

    return {
        "run_id": run_info["run_id"],
        "run_dir": run_info["run_dir"],
        "model_name": run_info["model_name"],
        "preset": run_info.get("preset"),
        "lambda_mono_real": float(run_info.get("lambda_mono_real", 0.0)),
        "lambda_mono_cf": float(run_info.get("lambda_mono_cf", 0.0)),
        "is_deep_model": run_info["is_deep_model"],
        "supports_s2_ref": bool(include_s2_ref),
        "force_drop_s2": bool(force_drop_s2),
        "effective_uses_s2_ref": bool(include_s2_ref and (not eff_force_drop_s2)),
        "time_independent_cohort_isolated": True,
        "protocol": run_info["protocol"],
        "processed_dir": os.path.normcase(str(processed_dir.resolve())),
        "train_sites": list(run_info["train_sites"]),
        "eval_sites": list(resolved_sites),
        "split": split,
        "use_offshore_tide": bool(use_offshore_tide),
        "s2_qc_filter": str(s2_qc_filter),
        "eval_stack_len": int(run_info["eval_stack_len"]),
        "mono_min_delta_h_m": float(run_info["mono_min_delta_h_m"]),
        "max_mono_pairs_per_patch": run_info["max_mono_pairs_per_patch"],
        "max_sweep_patches_per_site": (
            int(max_sweep_patches_per_site) if max_sweep_patches_per_site is not None else None
        ),
        "mvr_eps": float(mvr_eps),
        "min_unique_px": int(min_unique_px),
        "eval_seed": int(eval_seed),
        "sample_fingerprints": sample_fingerprints,
        "s2_source_overlap": _resolve_s2_source_overlap(split),
        "optical_ndvi_omitted_loso_guard": bool(split == "loso_test"),
        "donor_summary": ds_single.get_donor_summary(),
        "sweep_meta": {
            "n_sweep_patches_total": int(n_sweep_patches_total),
            "per_site_unique_sweep_scenes": {
                s: len(v) for s, v in sweep_scenes_by_site.items()
            },
            "sweep_levels_desc": "astro_p05, h_mid=(p05+p95)/2, astro_p95",
            "sweep_phase_mode": "preserve_scene_dh_dt",
        },
        "strata_pooled": strata_pooled,
        "strata_per_site": strata_per_site,
        "strata_pooled_time_independent": strata_pooled_indep,
        "strata_per_site_time_independent": strata_per_site_indep,
        "site_summary": site_summary,
    }

def _diff_opt(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    af, bf = float(a), float(b)
    if not (math.isfinite(af) and math.isfinite(bf)):
        return None
    return float(af - bf)

def _resolve_reference_result(
    model_results: Sequence[Dict[str, Any]],
    ref_spec: Optional[str],
    fallback_model_names: Union[str, Sequence[str]],
    *,
    auto_detect: bool,
) -> Optional[Dict[str, Any]]:
    if ref_spec is not None:
        spec_s = str(ref_spec).strip()
        spec_low = spec_s.lower()
        for res in model_results:
            if (
                str(res["run_id"]) == spec_s
                or str(res["run_dir"]) == spec_s
                or Path(str(res["run_dir"])).name == spec_s
                or str(res["model_name"]).lower() == spec_low
            ):
                return res
        raise ValueError(
            f"Reference model {ref_spec!r} not found among evaluated runs: "
            f"{[(r['run_id'], r['model_name']) for r in model_results]}"
        )
    if auto_detect:
        names = (
            [fallback_model_names]
            if isinstance(fallback_model_names, str)
            else [str(n) for n in fallback_model_names]
        )
        for fname in names:
            matches = [r for r in model_results if str(r["model_name"]).lower() == fname]
            if len(matches) == 1:
                return matches[0]
    return None

def _provenance_matches(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    keys = (
        "processed_dir",
        "split",
        "use_offshore_tide",
        "s2_qc_filter",
        "force_drop_s2",
        "eval_seed",
        "eval_stack_len",
        "mono_min_delta_h_m",
        "max_mono_pairs_per_patch",
        "max_sweep_patches_per_site",
        "mvr_eps",
        "min_unique_px",
    )
    for k in keys:
        if a.get(k) != b.get(k):
            return False
    return True

def _interpretation_note_for_status(status: str) -> str:
    if status == "indeterminate_nonfinite_predictions":
        return (
            "Indeterminate (non-finite predictions detected): metrics nulled to prevent NaN corruption."
        )
    if status == "indeterminate_low_sample":
        return (
            "Indeterminate (n_unique_px or n_unique_dyn_px < threshold): canopy-stratified model "
            "response reported for transparency only; insufficient unique spatial pixels for inference."
        )
    if status == "indeterminate_zero_optical_positives":
        return (
            "Indeterminate optical proxy (zero optical water positives, e.g. C3): "
            "deltas reflect canopy-stratified model response/sensitivity only; do NOT "
            "interpret as physical under-canopy inundation detection."
        )
    return "Evaluable optical proxy: canopy-stratified model response and proxy skill delta."

def _effective_uses_s2_mode(res: Dict[str, Any]) -> bool:
    if "effective_uses_s2_ref" in res:
        return bool(res["effective_uses_s2_ref"])
    return bool(res.get("supports_s2_ref", False)) and (not bool(res.get("force_drop_s2", False)))

def _resolve_no_tide_ref_for_modality(
    model_results: Sequence[Dict[str, Any]],
    *,
    uses_s2: bool,
    ambiguities_out: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    if uses_s2:
        priority_names = ("tdt_ms_s1_s2_no_tide",)
    else:
        priority_names = (
            "tdt_ms_sar_only_no_tide",
            "sar_tdt_unet_no_tide",
            "sar_tdt_fpn_no_tide",
            "tdt_ms_s1_s2_no_tide",
        )
    group_runs = [r for r in model_results if _effective_uses_s2_mode(r) == bool(uses_s2)]
    for fname in priority_names:
        matches = [r for r in group_runs if str(r["model_name"]).lower() == fname]
        if not matches:
            continue
        if len(matches) == 1:
            return matches[0]
        pure_nomono = [
            r
            for r in matches
            if float(r.get("lambda_mono_real", 0.0)) <= 0.0
            and float(r.get("lambda_mono_cf", 0.0)) <= 0.0
        ]
        if len(pure_nomono) == 1:
            return pure_nomono[0]
        rec = {
            "ref_kind": "ref_no_tide",
            "effective_uses_s2_ref": bool(uses_s2),
            "model_name": fname,
            "candidate_run_ids": [str(r["run_id"]) for r in matches],
            "reason": "multiple_same_modality_no_tide_candidates; specify --ref_no_tide explicitly",
        }
        if ambiguities_out is not None:
            ambiguities_out.append(rec)
        warnings.warn(
            f"Ambiguous ref_no_tide for effective_uses_s2_ref={uses_s2}: "
            f"candidates={rec['candidate_run_ids']}; skipping auto-pair (pass --ref_no_tide).",
            UserWarning,
            stacklevel=2,
        )
        return None
    return None

def compute_paired_model_deltas(
    model_results: Sequence[Dict[str, Any]],
    *,
    ref_no_tide: Optional[str] = None,
    ref_tide_only: Optional[str] = None,
    ref_sar_zero_param: Optional[str] = None,
    auto_detect_refs: bool = True,
    ambiguities_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    explicit_any = any(x is not None for x in (ref_no_tide, ref_tide_only, ref_sar_zero_param))
    allow_auto = bool(auto_detect_refs) and (not explicit_any)

    shared_refs: List[Tuple[str, Dict[str, Any]]] = []
    for ref_kind, ref_spec, default_names in (
        ("ref_tide_only", ref_tide_only, ("tide_only_stat",)),
        ("ref_sar_zero_param", ref_sar_zero_param, ("sar_zero_param",)),
    ):
        found = _resolve_reference_result(
            model_results, ref_spec, default_names, auto_detect=allow_auto
        )
        if found is not None:
            shared_refs.append((ref_kind, found))

    explicit_no_tide_ref: Optional[Dict[str, Any]] = None
    auto_no_tide_by_mode: Dict[bool, Optional[Dict[str, Any]]] = {}
    if ref_no_tide is not None:
        explicit_no_tide_ref = _resolve_reference_result(
            model_results, ref_no_tide, (), auto_detect=False
        )
    elif allow_auto:
        for mode_flag in (False, True):
            auto_no_tide_by_mode[mode_flag] = _resolve_no_tide_ref_for_modality(
                model_results, uses_s2=mode_flag, ambiguities_out=ambiguities_out
            )

    rows: List[Dict[str, Any]] = []
    for res in model_results:
        res_refs: List[Tuple[str, Dict[str, Any]]] = []
        if explicit_no_tide_ref is not None:
            res_refs.append(("ref_no_tide", explicit_no_tide_ref))
        elif allow_auto:
            r_nt = auto_no_tide_by_mode.get(_effective_uses_s2_mode(res))
            if r_nt is not None:
                res_refs.append(("ref_no_tide", r_nt))
        res_refs.extend(shared_refs)

        for ref_kind, ref_res in res_refs:
            if res["run_id"] == ref_res["run_id"]:
                continue
            if not _provenance_matches(res, ref_res):
                continue

            res_fp = res.get("sample_fingerprints") or {}
            ref_fp = ref_res.get("sample_fingerprints") or {}
            scope_pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
            if (
                sorted(str(s) for s in res["eval_sites"]) == sorted(str(s) for s in ref_res["eval_sites"])
                and res_fp.get("pooled") is not None
                and res_fp.get("pooled") == ref_fp.get("pooled")
            ):
                scope_pairs.append(("pooled", res["strata_pooled"], ref_res["strata_pooled"]))
                if res.get("strata_pooled_time_independent") and ref_res.get("strata_pooled_time_independent"):
                    scope_pairs.append(
                        (
                            "pooled",
                            res["strata_pooled_time_independent"],
                            ref_res["strata_pooled_time_independent"],
                        )
                    )
            common_sites = [
                s for s in res["strata_per_site"] if s in ref_res["strata_per_site"]
            ]
            res_site_fps = res_fp.get("per_site") or {}
            ref_site_fps = ref_fp.get("per_site") or {}
            for sname in common_sites:
                if (
                    sname in res_site_fps
                    and sname in ref_site_fps
                    and res_site_fps[sname] == ref_site_fps[sname]
                ):
                    scope_pairs.append(
                        (sname, res["strata_per_site"][sname], ref_res["strata_per_site"][sname])
                    )
                    res_ind_s = (res.get("strata_per_site_time_independent") or {}).get(sname)
                    ref_ind_s = (ref_res.get("strata_per_site_time_independent") or {}).get(sname)
                    if res_ind_s and ref_ind_s:
                        scope_pairs.append((sname, res_ind_s, ref_ind_s))

            for scope_name, m_axes, r_axes in scope_pairs:
                for ax_name, m_strata in m_axes.items():
                    if ax_name not in r_axes:
                        continue
                    r_strata = r_axes[ax_name]
                    for st_label, m_st in m_strata.items():
                        if st_label not in r_strata:
                            continue
                        r_st = r_strata[st_label]
                        status = str(m_st["penetration_inference_status"])
                        rows.append({
                            "run_id": res["run_id"],
                            "model_name": res["model_name"],
                            "ref_kind": ref_kind,
                            "ref_run_id": ref_res["run_id"],
                            "ref_model_name": ref_res["model_name"],
                            "split": res["split"],
                            "scope": scope_name,
                            "axis": ax_name,
                            "stratum": st_label,
                            "n_unique_px": int(m_st["n_unique_px"]),
                            "low_sample_warning": bool(m_st["low_sample_warning"]),
                            "penetration_inference_status": status,
                            "delta_dyn_iou": _diff_opt(
                                m_st["dynamic"]["iou"], r_st["dynamic"]["iou"]
                            ),
                            "delta_dyn_pr_auc": _diff_opt(
                                m_st["dynamic"].get("pr_auc"), r_st["dynamic"].get("pr_auc")
                            ),
                            "delta_within_px_tAUC": _diff_opt(
                                m_st["dynamic"].get("within_px_tAUC"),
                                r_st["dynamic"].get("within_px_tAUC"),
                            ),
                            "delta_dyn_recall": _diff_opt(
                                m_st["dynamic"]["recall"], r_st["dynamic"]["recall"]
                            ),
                            "delta_dyn_brier": _diff_opt(
                                m_st["dynamic"]["brier"], r_st["dynamic"]["brier"]
                            ),
                            "delta_hydro_mae": _diff_opt(
                                m_st["hydro"]["mae"], r_st["hydro"]["mae"]
                            ),
                            "delta_real_mvr": _diff_opt(
                                m_st["real_pairs"]["all"]["mvr"],
                                r_st["real_pairs"]["all"]["mvr"],
                            ),
                            "delta_real_mean_dp": _diff_opt(
                                m_st["real_pairs"]["all"]["mean_dp"],
                                r_st["real_pairs"]["all"]["mean_dp"],
                            ),
                            "delta_sweep_mvr_any": _diff_opt(
                                m_st["tide_sweep"]["sweep_mvr_any_step"],
                                r_st["tide_sweep"]["sweep_mvr_any_step"],
                            ),
                            "delta_sweep_range": _diff_opt(
                                m_st["tide_sweep"]["sweep_range_mean"],
                                r_st["tide_sweep"]["sweep_range_mean"],
                            ),
                            "interpretation_note": _interpretation_note_for_status(status),
                        })
    return rows

def _flatten_strata_rows(
    model_results: Sequence[Dict[str, Any]],
    site_covariate_summary: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for res in model_results:
        scopes: List[Tuple[str, Optional[float], Dict[str, Any]]] = [
            ("pooled", None, res["strata_pooled"])
        ]
        if res.get("strata_pooled_time_independent"):
            scopes.append(("pooled", None, res["strata_pooled_time_independent"]))
        for sname, s_axes in res["strata_per_site"].items():
            tr = site_covariate_summary.get(sname, {}).get("tidal_range_p05_p95_m")
            scopes.append((sname, tr, s_axes))
            s_ind = (res.get("strata_per_site_time_independent") or {}).get(sname)
            if s_ind:
                scopes.append((sname, tr, s_ind))

        for scope_name, site_tr, axes_dict in scopes:
            for ax_name, strata_dict in axes_dict.items():
                for st_label, st in strata_dict.items():
                    dyn = st["dynamic"]
                    hyd = st["hydro"]
                    rp_all = st["real_pairs"]["all"]
                    rp_sp = st["real_pairs"]["same_phase"]
                    sw = st["tide_sweep"]
                    cov = st["covariates"]
                    rslope = st.get("radar_tide_slope") or cov.get("deseasonalized_radar_tide_slope") or {}
                    rows.append({
                        "run_id": res["run_id"],
                        "model_name": res["model_name"],
                        "split": res["split"],
                        "scope": scope_name,
                        "site_tidal_range_m": site_tr,
                        "axis": ax_name,
                        "stratum": st_label,
                        "n_unique_px": st["n_unique_px"],
                        "n_unique_dyn_px": st["n_unique_dyn_px"],
                        "n_eval_obs_px": st["n_eval_obs_px"],
                        "low_sample_warning": st["low_sample_warning"],
                        "penetration_inference_status": st["penetration_inference_status"],
                        "s2_source_overlap": res["s2_source_overlap"],
                        "optical_ndvi_omitted_loso_guard": res["optical_ndvi_omitted_loso_guard"],
                        "mean_vh_db": cov["mean_vh_db"],
                        "mean_vh_minus_vv_db": cov["mean_vh_minus_vv_db"],
                        "mean_ndvi_med": cov["mean_ndvi_med"],
                        "radar_slope_status": rslope.get("status"),
                        "radar_slope_n_frames": rslope.get("n_frames"),
                        "vv_slope_db_per_m": rslope.get("vv_slope_db_per_m"),
                        "vv_p_value": rslope.get("vv_p_value"),
                        "vh_slope_db_per_m": rslope.get("vh_slope_db_per_m"),
                        "vh_p_value": rslope.get("vh_p_value"),
                        "dyn_n_pos_px": dyn["n_pos_px"],
                        "dyn_pos_rate": dyn["pos_rate"],
                        "dyn_pred_mean": dyn["pred_mean"],
                        "dyn_pred_std": dyn["pred_std"],
                        "dyn_iou": dyn["iou"],
                        "dyn_f1": dyn["f1"],
                        "dyn_precision": dyn["precision"],
                        "dyn_recall": dyn["recall"],
                        "dyn_brier": dyn["brier"],
                        "dyn_ece_10": dyn["ece_10"],
                        "dyn_pr_auc": dyn.get("pr_auc"),
                        "dyn_roc_auc": dyn.get("roc_auc"),
                        "within_px_tAUC": dyn.get("within_px_tAUC"),
                        "hydro_n_px": hyd["n_px"],
                        "hydro_mae": hyd["mae"],
                        "hydro_rmse": hyd["rmse"],
                        "hydro_r2": hyd["r2"],
                        "hydro_pearson_r": hyd["pearson_r"],
                        "hydro_spearman_rho": hyd["spearman_rho"],
                        "real_n_pair_obs_px": rp_all["n_pair_obs_px"],
                        "real_mvr": rp_all["mvr"],
                        "real_mean_viol": rp_all["mean_viol"],
                        "real_mean_dp": rp_all["mean_dp"],
                        "real_sp_n_pair_obs_px": rp_sp["n_pair_obs_px"],
                        "real_sp_mvr": rp_sp["mvr"],
                        "real_sp_mean_viol": rp_sp["mean_viol"],
                        "real_sp_mean_dp": rp_sp["mean_dp"],
                        "sweep_n_px": sw["n_px"],
                        "sweep_dp_mean": sw["sweep_dp_mean"],
                        "sweep_range_mean": sw["sweep_range_mean"],
                        "sweep_mvr_p05_p95": sw["sweep_mvr_p05_p95"],
                        "sweep_mvr_any_step": sw["sweep_mvr_any_step"],
                        "sweep_active_frac": sw["sweep_active_frac"],
                    })
    return rows

def _build_site_tidal_contrast_rows(
    model_results: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for res in model_results:
        for sname, s_entry in res["site_summary"].items():
            tr = s_entry["tidal_range_p05_p95_m"]
            for sc_lbl, st in s_entry["scopes"].items():
                dyn = st["dynamic"]
                hyd = st["hydro"]
                rp_all = st["real_pairs"]["all"]
                sw = st["tide_sweep"]
                rslope = st.get("radar_tide_slope") or {}
                rows.append({
                    "site": sname,
                    "tidal_range_p05_p95_m": tr,
                    "astro_p05_m": s_entry["astro_p05_m"],
                    "astro_p95_m": s_entry["astro_p95_m"],
                    "run_id": res["run_id"],
                    "model_name": res["model_name"],
                    "split": res["split"],
                    "zone_scope": sc_lbl,
                    "n_unique_px": st["n_unique_px"],
                    "n_eval_obs_px": st["n_eval_obs_px"],
                    "low_sample_warning": st["low_sample_warning"],
                    "penetration_inference_status": st["penetration_inference_status"],
                    "dyn_pos_rate": dyn["pos_rate"],
                    "dyn_iou": dyn["iou"],
                    "dyn_recall": dyn["recall"],
                    "dyn_brier": dyn["brier"],
                    "dyn_pr_auc": dyn.get("pr_auc"),
                    "within_px_tAUC": dyn.get("within_px_tAUC"),
                    "vv_slope_db_per_m": rslope.get("vv_slope_db_per_m"),
                    "vv_p_value": rslope.get("vv_p_value"),
                    "vh_slope_db_per_m": rslope.get("vh_slope_db_per_m"),
                    "vh_p_value": rslope.get("vh_p_value"),
                    "hydro_mae": hyd["mae"],
                    "hydro_r2": hyd["r2"],
                    "real_mvr": rp_all["mvr"],
                    "real_mean_dp": rp_all["mean_dp"],
                    "sweep_mvr_any_step": sw["sweep_mvr_any_step"],
                    "sweep_dp_mean": sw["sweep_dp_mean"],
                    "sweep_range_mean": sw["sweep_range_mean"],
                    "sweep_active_frac": sw["sweep_active_frac"],
                })
    rows.sort(
        key=lambda r: (
            float(r["tidal_range_p05_p95_m"])
            if r["tidal_range_p05_p95_m"] is not None
            else math.inf,
            str(r["site"]),
            str(r["zone_scope"]),
            str(r["run_id"]),
        )
    )
    return rows

def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})

STRATA_CSV_FIELDS: Tuple[str, ...] = (
    "run_id",
    "model_name",
    "split",
    "scope",
    "site_tidal_range_m",
    "axis",
    "stratum",
    "n_unique_px",
    "n_unique_dyn_px",
    "n_eval_obs_px",
    "low_sample_warning",
    "penetration_inference_status",
    "s2_source_overlap",
    "optical_ndvi_omitted_loso_guard",
    "mean_vh_db",
    "mean_vh_minus_vv_db",
    "mean_ndvi_med",
    "radar_slope_status",
    "radar_slope_n_frames",
    "vv_slope_db_per_m",
    "vv_p_value",
    "vh_slope_db_per_m",
    "vh_p_value",
    "dyn_n_pos_px",
    "dyn_pos_rate",
    "dyn_pred_mean",
    "dyn_pred_std",
    "dyn_iou",
    "dyn_f1",
    "dyn_precision",
    "dyn_recall",
    "dyn_brier",
    "dyn_ece_10",
    "dyn_pr_auc",
    "dyn_roc_auc",
    "within_px_tAUC",
    "hydro_n_px",
    "hydro_mae",
    "hydro_rmse",
    "hydro_r2",
    "hydro_pearson_r",
    "hydro_spearman_rho",
    "real_n_pair_obs_px",
    "real_mvr",
    "real_mean_viol",
    "real_mean_dp",
    "real_sp_n_pair_obs_px",
    "real_sp_mvr",
    "real_sp_mean_viol",
    "real_sp_mean_dp",
    "sweep_n_px",
    "sweep_dp_mean",
    "sweep_range_mean",
    "sweep_mvr_p05_p95",
    "sweep_mvr_any_step",
    "sweep_active_frac",
)

PAIRED_DELTAS_CSV_FIELDS: Tuple[str, ...] = (
    "run_id",
    "model_name",
    "ref_kind",
    "ref_run_id",
    "ref_model_name",
    "split",
    "scope",
    "axis",
    "stratum",
    "n_unique_px",
    "low_sample_warning",
    "penetration_inference_status",
    "delta_dyn_iou",
    "delta_dyn_pr_auc",
    "delta_within_px_tAUC",
    "delta_dyn_recall",
    "delta_dyn_brier",
    "delta_hydro_mae",
    "delta_real_mvr",
    "delta_real_mean_dp",
    "delta_sweep_mvr_any",
    "delta_sweep_range",
    "interpretation_note",
)

SITE_TIDAL_CONTRAST_CSV_FIELDS: Tuple[str, ...] = (
    "site",
    "tidal_range_p05_p95_m",
    "astro_p05_m",
    "astro_p95_m",
    "run_id",
    "model_name",
    "split",
    "zone_scope",
    "n_unique_px",
    "n_eval_obs_px",
    "low_sample_warning",
    "penetration_inference_status",
    "dyn_pos_rate",
    "dyn_iou",
    "dyn_recall",
    "dyn_brier",
    "dyn_pr_auc",
    "within_px_tAUC",
    "vv_slope_db_per_m",
    "vv_p_value",
    "vh_slope_db_per_m",
    "vh_p_value",
    "hydro_mae",
    "hydro_r2",
    "real_mvr",
    "real_mean_dp",
    "sweep_mvr_any_step",
    "sweep_dp_mean",
    "sweep_range_mean",
    "sweep_active_frac",
)

def run_canopy_boundary_diagnostics(
    run_dirs: Sequence[Union[str, Path]],
    *,
    split: str = "test_spatial",
    out_dir: Optional[Union[str, Path]] = None,
    processed_dir: Optional[Union[str, Path]] = None,
    sites: Optional[Sequence[str]] = None,
    eval_seed: int = 42,
    eval_batch_size: int = 4,
    mvr_eps: float = 0.01,
    min_unique_px: int = MIN_UNIQUE_PX_DEFAULT,
    max_sweep_patches_per_site: Optional[int] = None,
    ref_no_tide: Optional[str] = None,
    ref_tide_only: Optional[str] = None,
    ref_sar_zero_param: Optional[str] = None,
    force_drop_s2: bool = False,
    allow_cpu: bool = False,
) -> Dict[str, Any]:
    if not run_dirs:
        raise ValueError("`run_dirs` must be non-empty.")
    if split not in VALID_DIAG_SPLITS:
        raise ValueError(f"Unsupported split={split!r}; expected one of {VALID_DIAG_SPLITS}")

    device = resolve_device(prefer="auto", allow_cpu=bool(allow_cpu))
    site_cache_pool: Dict[Tuple[str, Tuple[str, ...], str, bool, str], Dict[str, Dict[str, Any]]] = {}
    site_covariate_summary: Dict[str, Dict[str, Any]] = {}
    model_results: List[Dict[str, Any]] = []

    for rdir in run_dirs:
        run_info = load_run_for_diagnostics(
            rdir, device, processed_dir_override=processed_dir
        )
        if split == "loso_test":
            use_offshore = True
            eval_sites = (
                [str(s) for s in sites]
                if sites is not None
                else ([str(run_info["target_site"])] if run_info["target_site"] else [])
            )
            if not eval_sites:
                raise ValueError(
                    f"Run {rdir} has no `target_site` for loso_test; pass `--sites` explicitly."
                )
        else:
            use_offshore = bool(run_info["use_offshore_default"])
            eval_sites = (
                [str(s) for s in sites] if sites is not None else list(run_info["train_sites"])
            )

        cache_key = (
            str(Path(run_info["processed_dir"]).resolve()),
            tuple(eval_sites),
            split,
            bool(use_offshore),
            str(run_info["s2_qc_filter"]),
        )
        if cache_key not in site_cache_pool:
            site_cache_pool[cache_key] = build_site_stratification_cache(
                run_info["processed_dir"],
                eval_sites,
                split=split,
                use_offshore_tide=use_offshore,
                s2_qc_filter=run_info["s2_qc_filter"],
            )
        sc_for_run = site_cache_pool[cache_key]
        for sname, sdata in sc_for_run.items():
            site_covariate_summary[sname] = dict(sdata["covariate_summary"])

        res = evaluate_run_canopy_diagnostics(
            run_info,
            split=split,
            device=device,
            eval_sites=eval_sites,
            site_cache=sc_for_run,
            eval_seed=int(eval_seed),
            eval_batch_size=int(eval_batch_size),
            mvr_eps=float(mvr_eps),
            min_unique_px=int(min_unique_px),
            max_sweep_patches_per_site=max_sweep_patches_per_site,
            force_drop_s2=bool(force_drop_s2),
        )
        model_results.append(res)
        del run_info
        empty_device_cache(device)

    paired_delta_ambiguities: List[Dict[str, Any]] = []
    paired_deltas = compute_paired_model_deltas(
        model_results,
        ref_no_tide=ref_no_tide,
        ref_tide_only=ref_tide_only,
        ref_sar_zero_param=ref_sar_zero_param,
        ambiguities_out=paired_delta_ambiguities,
    )
    strata_rows = _flatten_strata_rows(model_results, site_covariate_summary)
    site_tidal_contrast = _build_site_tidal_contrast_rows(model_results)

    report: Dict[str, Any] = {
        "schema_version": DIAG_SCHEMA_VERSION,
        "scientific_framing": SCIENTIFIC_FRAMING,
        "split": split,
        "force_drop_s2": bool(force_drop_s2),
        "eval_seed": int(eval_seed),
        "mvr_eps": float(mvr_eps),
        "min_unique_px_threshold": int(min_unique_px),
        "s2_source_overlap": _resolve_s2_source_overlap(split),
        "optical_ndvi_omitted_loso_guard": bool(split == "loso_test"),
        "delta_sign_convention": "target_model - reference_model",
        "paired_delta_ambiguities": paired_delta_ambiguities,
        "locked_bin_edges": {
            "optical_ndvi_fixed": [
                {"label": lbl, "lo": (None if not math.isfinite(lo) else lo), "hi": (None if not math.isfinite(hi) else hi)}
                for lbl, lo, hi in OPTICAL_NDVI_FIXED_BINS
            ],
            "radar_vh_fixed_db": [
                {"label": lbl, "lo": (None if not math.isfinite(lo) else lo), "hi": (None if not math.isfinite(hi) else hi)}
                for lbl, lo, hi in RADAR_VH_FIXED_BINS
            ],
            "dist_to_water_m": [
                {"label": lbl, "lo": (None if not math.isfinite(lo) else lo), "hi": (None if not math.isfinite(hi) else hi)}
                for lbl, lo, hi in DIST_TO_WATER_BINS
            ],
        },
        "site_covariate_summary": site_covariate_summary,
        "models": model_results,
        "paired_deltas": paired_deltas,
        "site_tidal_contrast": site_tidal_contrast,
    }

    if out_dir is not None:
        odir = Path(out_dir)
        odir.mkdir(parents=True, exist_ok=True)
        (odir / "canopy_boundary_report.json").write_text(
            json.dumps(_sanitize_json_value(report), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        _write_csv(odir / "strata_summary.csv", strata_rows, STRATA_CSV_FIELDS)
        _write_csv(odir / "paired_deltas.csv", paired_deltas, PAIRED_DELTAS_CSV_FIELDS)
        _write_csv(
            odir / "site_tidal_contrast.csv",
            site_tidal_contrast,
            SITE_TIDAL_CONTRAST_CSV_FIELDS,
        )

    return report

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline canopy-stratified C-band SAR observability and retrieval diagnostics (multi-source and SAR-only fallback)."
    )
    parser.add_argument(
        "--run_dirs",
        nargs="+",
        required=True,
        help="One or more trained run directories containing best.pt and config_snapshot.yaml.",
    )
    parser.add_argument(
        "--split",
        default="test_spatial",
        choices=list(VALID_DIAG_SPLITS),
        help="Held-out split to diagnose (default: test_spatial).",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Output directory for canopy_boundary_report.json and flat CSV tables.",
    )
    parser.add_argument(
        "--processed_dir",
        default=None,
        help="Optional override for dataset processed dataset root directory.",
    )
    parser.add_argument(
        "--sites",
        nargs="+",
        default=None,
        help="Optional override list of site names to evaluate.",
    )
    parser.add_argument("--eval_seed", type=int, default=42, help="Deterministic eval seed (default: 42).")
    parser.add_argument("--eval_batch_size", type=int, default=4, help="Eval batch size (default: 4).")
    parser.add_argument("--mvr_eps", type=float, default=0.01, help="Monotonicity violation epsilon (default: 0.01).")
    parser.add_argument(
        "--min_unique_px",
        type=int,
        default=MIN_UNIQUE_PX_DEFAULT,
        help="Minimum unique spatial pixels per stratum before indeterminate_low_sample warning (default: 500).",
    )
    parser.add_argument(
        "--max_sweep_patches_per_site",
        type=int,
        default=None,
        help="Optional cap on fixed-image tide sweep patches per site (default: all split patches).",
    )
    parser.add_argument(
        "--ref_no_tide",
        default=None,
        help="Reference run_id or model_name for no-tide ablation paired deltas.",
    )
    parser.add_argument(
        "--ref_tide_only",
        default=None,
        help="Reference run_id or model_name for tide-only baseline paired deltas.",
    )
    parser.add_argument(
        "--ref_sar_zero",
        "--ref_sar_zero_param",
        dest="ref_sar_zero_param",
        default=None,
        help="Reference run_id or model_name for zero-parameter SAR physical rule paired deltas.",
    )
    parser.add_argument(
        "--force_drop_s2",
        action="store_true",
        help="Force SAR-only fallback mode (zero out S2 reference) for multi-source checkpoints.",
    )
    parser.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Allow CPU fallback when neither CUDA nor Intel XPU is available.",
    )
    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_canopy_boundary_diagnostics(
        args.run_dirs,
        split=args.split,
        out_dir=args.out_dir,
        processed_dir=args.processed_dir,
        sites=args.sites,
        eval_seed=int(args.eval_seed),
        eval_batch_size=int(args.eval_batch_size),
        mvr_eps=float(args.mvr_eps),
        min_unique_px=int(args.min_unique_px),
        max_sweep_patches_per_site=args.max_sweep_patches_per_site,
        ref_no_tide=args.ref_no_tide,
        ref_tide_only=args.ref_tide_only,
        ref_sar_zero_param=args.ref_sar_zero_param,
        force_drop_s2=bool(args.force_drop_s2),
        allow_cpu=bool(args.allow_cpu),
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
