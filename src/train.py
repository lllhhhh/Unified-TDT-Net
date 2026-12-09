"""Training and evaluation CLI for Unified TDT-Net and baseline models."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler
import numpy as np
import yaml

from src.data.dataset import (
    TidalInundationDataset,
    SiteArrayCache,
    VALID_S2_REF_TRAIN_POLICIES,
    compute_pooled_train_stats,
    compute_train_zone_class_weights,
    create_tidal_dataloader,
    load_site_train_stats,
)
from src.data.labels import encode_tide_state
from src.device import (
    autocast_context,
    empty_device_cache,
    get_device_info,
    resolve_device,
    seed_device,
    synchronize_device,
)
from src.eval.evaluator import (
    S2_REF_BATCH_KEYS,
    compute_supported_tide_interval,
    evaluate_causal_tide_interventions,
    evaluate_dynamic_inundation,
    evaluate_monotonicity_and_tide_sweep,
    evaluate_static_tasks,
    evaluate_val_supported_tide_guard,
)
from src.models.baselines import (
    ALL_DEEP_MODEL_NAMES,
    DEEP_MODEL_NAMES,
    MULTISOURCE_DEEP_MODEL_NAMES,
    NON_DEEP_BASELINE_NAMES,
    SARLinearBaseline,
    SARZeroParamRule,
    TideOnlyLogisticBaseline,
    build_model,
)
from src.models.multitask_losses import MultiTaskTidalLoss, compute_counterfactual_mono_loss
from src.models.tdt_net import VALID_FILM_SCOPES, disable_stochastic_layers

VALID_PROTOCOLS: Tuple[str, ...] = ("pooled", "single_site", "loso")
ALL_MODEL_NAMES: Tuple[str, ...] = ALL_DEEP_MODEL_NAMES + NON_DEEP_BASELINE_NAMES

EXPERIMENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "sar_zero_param": {
        "model_name": "sar_zero_param",
        "include_s2_ref": False,
        "s2_drop_prob": 0.0,
        "lambda_mono_real": 0.0,
        "lambda_mono_cf": 0.0,
    },
    "s2_ref_only_unet": {
        "model_name": "s2_ref_only_unet",
        "include_s2_ref": True,
        "s2_drop_prob": 0.0,
        "lambda_mono_real": 0.0,
        "lambda_mono_cf": 0.0,
    },
    "tdt_ms_sar_only_no_tide": {
        "model_name": "tdt_ms_sar_only_no_tide",
        "include_s2_ref": False,
        "s2_drop_prob": 0.0,
        "lambda_mono_real": 0.0,
        "lambda_mono_cf": 0.0,
    },
    "tdt_ms_sar_only_no_tide_realmono": {
        "model_name": "tdt_ms_sar_only_no_tide",
        "include_s2_ref": False,
        "s2_drop_prob": 0.0,
        "lambda_mono_real": 0.10,
        "lambda_mono_cf": 0.0,
    },
    "tdt_ms_sar_only_mono": {
        "model_name": "tdt_ms_sar_only_tide",
        "include_s2_ref": False,
        "s2_drop_prob": 0.0,
        "lambda_mono_real": 0.10,
        "lambda_mono_cf": 0.05,
    },
    "tdt_ms_s1_s2_no_tide": {
        "model_name": "tdt_ms_s1_s2_no_tide",
        "include_s2_ref": True,
        "s2_drop_prob": 0.40,
        "lambda_mono_real": 0.0,
        "lambda_mono_cf": 0.0,
    },
    "tdt_ms_s1_s2_nomono": {
        "model_name": "tdt_ms_unified",
        "include_s2_ref": True,
        "s2_drop_prob": 0.40,
        "lambda_mono_real": 0.0,
        "lambda_mono_cf": 0.0,
    },
    "tdt_ms_unified_mono_nodrop": {
        "model_name": "tdt_ms_unified",
        "include_s2_ref": True,
        "s2_drop_prob": 0.0,
        "lambda_mono_real": 0.10,
        "lambda_mono_cf": 0.05,
    },
    "tdt_ms_unified_mono": {
        "model_name": "tdt_ms_unified",
        "include_s2_ref": True,
        "s2_drop_prob": 0.40,
        "lambda_mono_real": 0.10,
        "lambda_mono_cf": 0.05,
    },
    "unet_r18_ms_concat_mono": {
        "model_name": "unet_r18_ms_concat",
        "include_s2_ref": True,
        "s2_drop_prob": 0.40,
        "lambda_mono_real": 0.10,
        "lambda_mono_cf": 0.05,
    },
}

def apply_experiment_preset(cfg: Dict[str, Any], preset_id: str) -> Dict[str, Any]:
    pid = str(preset_id).strip()
    if pid not in EXPERIMENT_PRESETS:
        raise ValueError(
            f"Unknown preset={preset_id!r}; expected one of {sorted(EXPERIMENT_PRESETS.keys())}"
        )
    spec = EXPERIMENT_PRESETS[pid]
    out = copy.deepcopy(cfg)
    out["preset"] = pid
    out.setdefault("model", {})["name"] = str(spec["model_name"])
    if str(spec["model_name"]).startswith("tdt_ms_"):
        out["model"]["film_scope"] = "decoder_inund_only"
    out.setdefault("data", {})["include_s2_ref"] = bool(spec["include_s2_ref"])
    out["data"]["s2_drop_prob"] = float(spec["s2_drop_prob"])
    out.setdefault("loss", {})["lambda_mono_real"] = float(spec["lambda_mono_real"])
    out["loss"]["lambda_mono"] = float(spec["lambda_mono_real"])
    out["loss"]["lambda_mono_cf"] = float(spec["lambda_mono_cf"])
    return out

def validate_experiment_preset(cfg: Dict[str, Any]) -> Optional[str]:
    raw_pid = cfg.get("preset")
    if raw_pid is None or str(raw_pid).strip() == "":
        return None
    pid = str(raw_pid).strip()
    if pid not in EXPERIMENT_PRESETS:
        raise ValueError(
            f"Unknown preset={pid!r}; expected one of {sorted(EXPERIMENT_PRESETS.keys())}"
        )
    spec = EXPERIMENT_PRESETS[pid]
    m_name = str((cfg.get("model") or {}).get("name", "")).strip().lower()
    raw_fs = (cfg.get("model") or {}).get("film_scope")
    film_scope = (
        str(raw_fs).strip().lower()
        if (raw_fs is not None and str(raw_fs).strip())
        else "backbone_and_decoder"
    )
    inc_s2 = bool((cfg.get("data") or {}).get("include_s2_ref", False))
    drop_p = float((cfg.get("data") or {}).get("s2_drop_prob", 0.0))
    l_real = _resolve_lambda_mono_real(cfg.get("loss") or {})
    l_cf = float((cfg.get("loss") or {}).get("lambda_mono_cf", 0.0))

    mismatches: List[str] = []
    if m_name != spec["model_name"]:
        mismatches.append(f"model.name={m_name!r} != {spec['model_name']!r}")
    if spec["model_name"].startswith("tdt_ms_") and film_scope != "decoder_inund_only":
        mismatches.append(f"model.film_scope={film_scope!r} != 'decoder_inund_only'")
    if inc_s2 is not bool(spec["include_s2_ref"]):
        mismatches.append(f"data.include_s2_ref={inc_s2!r} != {spec['include_s2_ref']!r}")
    if not math.isclose(drop_p, float(spec["s2_drop_prob"]), abs_tol=1e-9):
        mismatches.append(f"data.s2_drop_prob={drop_p} != {spec['s2_drop_prob']}")
    if not math.isclose(l_real, float(spec["lambda_mono_real"]), abs_tol=1e-9):
        mismatches.append(f"loss.lambda_mono_real={l_real} != {spec['lambda_mono_real']}")
    if not math.isclose(l_cf, float(spec["lambda_mono_cf"]), abs_tol=1e-9):
        mismatches.append(f"loss.lambda_mono_cf={l_cf} != {spec['lambda_mono_cf']}")

    repo_root = Path(__file__).resolve().parents[1]
    proc_dir_raw = (cfg.get("paths") or {}).get("processed_dir")
    if proc_dir_raw is not None and str(proc_dir_raw).strip():
        proc_path = Path(str(proc_dir_raw)).resolve()
        legacy_roots = {
            os.path.normcase(str((repo_root / "data" / "processed_sar").resolve())),
            os.path.normcase(str((Path.cwd() / "data" / "processed_sar").resolve())),
        }
        if any(os.path.normcase(str(a)) in legacy_roots for a in (proc_path, *proc_path.parents)):
            mismatches.append(
                f"paths.processed_dir={proc_dir_raw!r} points to legacy SAR-only store; presets require tdt_ms_v1 store"
            )
        else:
            all_check_sites: List[str] = [str(s) for s in (cfg.get("sites") or [])]
            tgt_s = cfg.get("target_site")
            if tgt_s is not None and str(tgt_s).strip() and str(tgt_s).strip() not in all_check_sites:
                all_check_sites.append(str(tgt_s).strip())
            for sname in all_check_sites:
                zpath = proc_path / sname / f"{sname}.zarr"
                if zpath.exists():
                    import zarr as _zarr
                    z_sch = str(_zarr.open_group(str(zpath), mode="r").attrs.get("schema_version", ""))
                    if z_sch != "tdt_ms_v1":
                        mismatches.append(
                            f"site={sname!r} Zarr schema_version={z_sch!r} != 'tdt_ms_v1'"
                        )
    if mismatches:
        raise ValueError(
            f"Preset contract violation for preset={pid!r}: " + "; ".join(mismatches)
        )
    return pid

def _describe_model_compute_footprint(
    model_name: str,
    model: nn.Module,
    *,
    is_deep: bool,
    n_params: int,
    n_trainable_params: int,
) -> Dict[str, Any]:
    has_s1 = getattr(model, "s1_backbone", None) is not None
    has_s2 = getattr(model, "s2_backbone", None) is not None
    if not is_deep:
        n_enc = 0
        enc_desc = f"non_deep_baseline ({model_name})"
    elif has_s1 and has_s2:
        n_enc = 2
        enc_desc = "dual_resnet18_s1_s2 (S2_ref encoded 1x/patch + S1 encoded Tx/patch + gated fusion)"
    elif has_s2 and not has_s1:
        n_enc = 1
        enc_desc = "single_resnet18_s2_ref_only (encoded 1x/patch, static broadcast)"
    elif model_name == "unet_r18_ms_concat":
        n_enc = 1
        enc_desc = "single_resnet18_16ch_early_concat (encoded Tx/patch)"
    elif has_s1:
        n_enc = 1
        enc_desc = "single_resnet18_s1_only (encoded Tx/patch)"
    else:
        n_enc = 1
        enc_desc = f"single_encoder ({model_name}, encoded Tx/patch)"
    return {
        "n_params": int(n_params),
        "n_trainable_params": int(n_trainable_params),
        "n_encoders": int(n_enc),
        "encoder_desc": enc_desc,
    }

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

def _dump_json_strict(obj: Any) -> str:
    return json.dumps(_sanitize_json_value(obj), ensure_ascii=False, indent=2, allow_nan=False)

def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

def load_train_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    default_cfg: Dict[str, Any] = {
        "paths": {"processed_dir": "data/processed_multisource", "runs_dir": "runs"},
        "preset": None,
        "protocol": "pooled",
        "sites": ["gaoqiao_shankou", "maipo_futian", "sundarbans_west"],
        "target_site": None,
        "data": {
            "s2_qc_filter": "usable",
            "temporal_stack_len": 6,
            "eval_stack_len": 8,
            "train_stack_sampling": "tide_stratified",
            "mono_min_delta_h_m": 0.30,
            "max_mono_pairs_per_patch": 32,
            "cache_in_memory": False,
            "include_s2_ref": False,
            "force_drop_s2": False,
            "s2_ref_train_policy": "train_pool",
            "s2_drop_prob": 0.0,
            "s2_cutout_prob": 0.0,
            "s2_jitter_prob": 0.0,
            "num_workers": 0,
            "pin_memory": False,
        },
        "model": {
            "name": "sar_tdt_fpn_full",
            "film_scope": "backbone_and_decoder",
            "pretrained": True,
            "freeze_backbone_bn": True,
            "fpn_channels": 128,
            "tide_hidden": 64,
        },
        "loss": {
            "lambda_inund": 1.0,
            "lambda_zone": 1.0,
            "lambda_hydro": 1.0,
            "hydro_intertidal_weight": 1.0,
            "lambda_tide_aux": 0.0,
            "lambda_mono": 0.0,
            "lambda_mono_real": None,
            "lambda_mono_cf": 0.0,
            "mono_real_eps": 0.01,
            "mono_cross_phase_weight": 0.0,
            "zone_weight_power": 0.5,
            "zone_weight_min": 0.5,
            "zone_weight_max": 5.0,
        },
        "train": {
            "seed": 42,
            "epochs": 40,
            "batch_size": 4,
            "eval_batch_size": 4,
            "lr": 3.0e-4,
            "weight_decay": 1.0e-2,
            "grad_clip_norm": 1.0,
            "patience": 8,
            "mono_warmup_epochs": 0,
            "amp_enabled": True,
        },
        "eval": {
            "eval_seed": 42,
            "mvr_eps": 0.01,
            "max_sweep_patches_per_site": 16,
            "val_tide_guard_enabled": False,
            "val_tide_guard_max_mvr": 0.05,
        },
        "baselines": {
            "sar_zero_param": {"vv_thr": -16.0, "vh_thr": -22.0, "scale": 2.0},
            "sar_linear_stat": {"max_samples": 50000},
        },
    }
    if config_path is None:
        return default_cfg
    with Path(config_path).open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    return _deep_merge(default_cfg, loaded)

def _get_short_git_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"

def _get_git_status_short() -> List[str]:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return [line.rstrip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []

def _sanitize_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip()).strip("_")
    return cleaned or "exp"

def _make_run_dir(runs_dir: Path, git_hash: str, exp_name: str) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    base_name = f"{ts}_{git_hash}_{_sanitize_name(exp_name)}"
    cand = runs_dir / base_name
    suffix = 1
    while cand.exists():
        cand = runs_dir / f"{base_name}_{suffix}"
        suffix += 1
    cand.mkdir(parents=True, exist_ok=False)
    return cand

def _set_all_seeds(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    seed_device(seed, device)

def _canonical_site(processed_dir: Path, site: str) -> str:
    return os.path.normcase(str((processed_dir / str(site)).resolve()))

def _resolve_protocol_sites(
    processed_dir: Path,
    protocol: str,
    sites: Sequence[str],
    target_site: Optional[str],
) -> Tuple[List[str], Optional[str], bool]:
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(f"Unsupported protocol={protocol!r}; expected one of {VALID_PROTOCOLS}")
    site_list = [str(s) for s in sites]
    if not site_list:
        raise ValueError("At least one site must be specified.")

    if protocol == "single_site":
        if len(site_list) != 1:
            raise ValueError(f"protocol='single_site' expects exactly 1 site, got {site_list}")
        return site_list, None, False

    if protocol == "pooled":
        return site_list, None, False

    if not target_site:
        raise ValueError("protocol='loso' requires `--target_site` to be specified.")
    target_key = _canonical_site(processed_dir, target_site)
    source_sites = [s for s in site_list if _canonical_site(processed_dir, s) != target_key]
    if not source_sites:
        raise ValueError(
            f"protocol='loso' has no source sites after excluding target_site={target_site!r} from {site_list}"
        )
    return source_sites, str(target_site), True

def _serialize_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in stats.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, dict):
            out[k] = _serialize_stats(v)
        else:
            out[k] = v
    return out

def _evaluate_split_bundle(
    model: nn.Module,
    *,
    processed_dir: Path,
    eval_sites: Sequence[str],
    split: str,
    stats: Dict[str, Any],
    use_offshore_tide: bool,
    data_cfg: Dict[str, Any],
    eval_cfg: Dict[str, Any],
    eval_batch_size: int,
    seed: int,
    device: torch.device,
    amp_enabled: bool,
    include_raw_s1_db: bool = False,
    include_s2_ref: bool = False,
    force_drop_s2: bool = False,
    allow_loso_lag_sensitivity: bool = False,
) -> Dict[str, Any]:
    s2_qc = str(data_cfg["s2_qc_filter"])
    eval_stack_len = int(data_cfg["eval_stack_len"])
    mono_dh = float(data_cfg["mono_min_delta_h_m"])
    max_mono = data_cfg.get("max_mono_pairs_per_patch")
    nw = int(data_cfg.get("num_workers", 0))
    pm = bool(data_cfg.get("pin_memory", False))
    cache_in_memory = bool(data_cfg.get("cache_in_memory", False))
    shared_cache = SiteArrayCache() if cache_in_memory else None

    ds_stack = TidalInundationDataset(
        processed_dir,
        eval_sites,
        split=split,
        mode="temporal_stack",
        s2_qc_filter=s2_qc,
        use_offshore_tide=use_offshore_tide,
        stats=stats,
        temporal_stack_len=eval_stack_len,
        train_stack_sampling="deterministic",
        include_raw_s1_db=include_raw_s1_db,
        include_s2_ref=include_s2_ref,
        force_drop_s2=force_drop_s2,
        allow_loso_lag_sensitivity=allow_loso_lag_sensitivity,
        cache_in_memory=cache_in_memory,
        shared_cache=shared_cache,
        seed=seed,
    )
    ds_single = TidalInundationDataset(
        processed_dir,
        eval_sites,
        split=split,
        mode="single_frame",
        s2_qc_filter=s2_qc,
        use_offshore_tide=use_offshore_tide,
        stats=stats,
        include_raw_s1_db=include_raw_s1_db,
        include_s2_ref=include_s2_ref,
        force_drop_s2=force_drop_s2,
        allow_loso_lag_sensitivity=allow_loso_lag_sensitivity,
        cache_in_memory=cache_in_memory,
        shared_cache=shared_cache,
        seed=seed,
    )
    ds_mono = TidalInundationDataset(
        processed_dir,
        eval_sites,
        split=split,
        mode="mono_pair",
        s2_qc_filter=s2_qc,
        use_offshore_tide=use_offshore_tide,
        stats=stats,
        mono_min_delta_h_m=mono_dh,
        max_mono_pairs_per_patch=max_mono,
        include_raw_s1_db=include_raw_s1_db,
        include_s2_ref=include_s2_ref,
        force_drop_s2=force_drop_s2,
        allow_loso_lag_sensitivity=allow_loso_lag_sensitivity,
        cache_in_memory=cache_in_memory,
        shared_cache=shared_cache,
        seed=seed,
    )

    dl_stack = create_tidal_dataloader(
        ds_stack, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
    )
    dl_single = create_tidal_dataloader(
        ds_single, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
    )
    dl_mono = (
        create_tidal_dataloader(
            ds_mono, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
        )
        if len(ds_mono) > 0
        else None
    )

    static_res = evaluate_static_tasks(model, dl_stack, device, amp_enabled=amp_enabled)
    dyn_res = evaluate_dynamic_inundation(
        model, dl_single, device, donor_summary=ds_single.get_donor_summary(), amp_enabled=amp_enabled
    )
    mono_res = evaluate_monotonicity_and_tide_sweep(
        model,
        dl_mono,
        dl_single,
        device,
        tide_stats=ds_single.tide_stats,
        astro_ref_by_site=ds_single.get_astro_ref_by_site(),
        eps=float(eval_cfg.get("mvr_eps", 0.01)),
        max_sweep_patches_per_site=int(eval_cfg.get("max_sweep_patches_per_site", 16)),
        amp_enabled=amp_enabled,
    )

    return {
        "split": split,
        "sites": list(eval_sites),
        "include_s2_ref": bool(include_s2_ref),
        "force_drop_s2": bool(force_drop_s2),
        "allow_loso_lag_sensitivity": bool(allow_loso_lag_sensitivity),
        "n_stack_samples": int(len(ds_stack)),
        "n_single_samples": int(len(ds_single)),
        "n_mono_samples": int(len(ds_mono)),
        "static": static_res,
        "dynamic": dyn_res,
        "monotonicity": mono_res,
    }

def compute_mono_warmup_scale(
    epoch: int,
    mono_warmup_epochs: int,
    mono_active: bool,
) -> float:
    if not mono_active:
        return 0.0
    if int(mono_warmup_epochs) <= 0:
        return 1.0
    return float(min(1.0, max(0.0, float(int(epoch) - 1) / float(int(mono_warmup_epochs)))))

def _resolve_lambda_mono_real(loss_cfg: Dict[str, Any]) -> float:
    val = loss_cfg.get("lambda_mono_real")
    if val is not None:
        return float(val)
    return float(loss_cfg.get("lambda_mono", 0.0))

def _train_one_epoch(
    model: nn.Module,
    criterion: MultiTaskTidalLoss,
    optimizer: torch.optim.Optimizer,
    loader: Any,
    device: torch.device,
    *,
    amp_enabled: bool,
    grad_clip_norm: float,
    epoch: int = 1,
    mono_warmup_epochs: int = 0,
    lambda_mono_real: Optional[float] = None,
    lambda_mono_cf: Optional[float] = None,
    tide_stats: Optional[Dict[str, float]] = None,
    tide_support_by_site: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None,
    cf_rng: Optional[np.random.Generator] = None,
    mono_min_delta_h_m: float = 0.30,
    slack_dh_dt_mh: float = 0.08,
) -> Dict[str, float]:
    model.train()
    base_lambda_real = (
        float(criterion.lambda_mono) if lambda_mono_real is None else float(lambda_mono_real)
    )
    base_lambda_cf = (
        float(getattr(criterion, "lambda_mono_cf", 0.0))
        if lambda_mono_cf is None
        else float(lambda_mono_cf)
    )
    mono_active = (base_lambda_real > 0.0) or (base_lambda_cf > 0.0)
    mono_scale = compute_mono_warmup_scale(epoch, mono_warmup_epochs, mono_active)
    eff_lambda_mono_real = base_lambda_real * mono_scale
    eff_lambda_mono_cf = base_lambda_cf * mono_scale

    run_cf = (
        eff_lambda_mono_cf > 0.0
        and bool(getattr(model, "uses_tide_conditioning", False))
        and tide_stats is not None
        and tide_support_by_site is not None
    )
    rng = cf_rng if cf_rng is not None else np.random.default_rng(10007 + int(epoch))

    totals: Dict[str, float] = {
        "total": 0.0,
        "inund": 0.0,
        "zone": 0.0,
        "hydro": 0.0,
        "tide_aux": 0.0,
        "mono": 0.0,
        "mono_cf": 0.0,
    }
    n_steps = 0
    n_skipped_batches = 0
    mono_real_pairs_total = 0
    mono_real_px_total = 0
    cf_eligible_total = 0
    cf_skipped_unsupported_total = 0
    cf_px_total = 0

    for batch in loader:
        if not batch:
            continue
        frame_valid = batch["frame_valid"].to(device=device, non_blocking=False)
        if not bool(frame_valid.any().item()):
            n_skipped_batches += 1
            continue

        s1 = batch["s1"].to(device=device, non_blocking=False)
        tide_state = batch["tide_state"].to(device=device, non_blocking=False)
        tide_valid = batch["tide_valid"].to(device=device, non_blocking=False)

        s2_kwargs: Dict[str, torch.Tensor] = {}
        if bool(getattr(model, "supports_s2_ref", False)):
            for sk in S2_REF_BATCH_KEYS:
                if sk in batch and batch[sk] is not None:
                    s2_kwargs[sk] = batch[sk].to(device=device, non_blocking=False)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, enabled=amp_enabled):
            outputs = model(
                s1,
                tide_state,
                frame_valid=frame_valid,
                tide_valid=tide_valid,
                **s2_kwargs,
            )

        loss, stats = criterion(outputs, batch, lambda_mono_override=eff_lambda_mono_real)
        mono_real_pairs_total += int(stats.get("mono_real_pairs", 0.0))
        mono_real_px_total += int(stats.get("mono_real_px", 0.0))

        loss_cf_val = 0.0
        if run_cf and ("h_eff_m" in batch) and ("dh_dt_mh" in batch):
            assert tide_stats is not None and tide_support_by_site is not None
            b_sz, t_sz = s1.shape[0], s1.shape[1]
            fv_cpu = batch["frame_valid"].detach().cpu().numpy().astype(bool)
            tv_cpu = batch["tide_valid"].detach().cpu().numpy().astype(bool) & fv_cpu
            h_cpu = batch["h_eff_m"].detach().cpu().numpy()
            dh_cpu = batch["dh_dt_mh"].detach().cpu().numpy()
            p05_cpu = (
                batch["astro_p05_m"].detach().cpu().numpy()
                if "astro_p05_m" in batch
                else None
            )
            p95_cpu = (
                batch["astro_p95_m"].detach().cpu().numpy()
                if "astro_p95_m" in batch
                else None
            )
            s1_valid_t = batch["s1_valid"].to(device=device, non_blocking=False, dtype=torch.bool)
            cc_t = batch["coastal_conn"].to(device=device, non_blocking=False, dtype=torch.bool)
            s1_valid_cpu = batch["s1_valid"].detach().cpu().numpy().astype(bool)
            cc_cpu = batch["coastal_conn"].detach().cpu().numpy().astype(bool)
            metas = batch.get("meta")

            s1_cf_list: List[torch.Tensor] = []
            cf_b_idx_list: List[int] = []
            tide_lo_list: List[np.ndarray] = []
            tide_hi_list: List[np.ndarray] = []
            mask_cf_list: List[torch.Tensor] = []

            h_mean = float(tide_stats["h_mean"])
            h_std = float(tide_stats["h_std"])
            dh_dt_std = float(tide_stats["dh_dt_std"])
            delta_min = float(mono_min_delta_h_m)

            for bi in range(b_sz):
                valid_ts = [
                    ti
                    for ti in range(t_sz)
                    if bool(tv_cpu[bi, ti])
                    and math.isfinite(float(h_cpu[bi, ti]))
                    and math.isfinite(float(dh_cpu[bi, ti]))
                    and bool((s1_valid_cpu[bi, ti] & cc_cpu[bi]).any())
                ]
                if not valid_ts:
                    continue
                ti = int(valid_ts[int(rng.integers(0, len(valid_ts)))])
                sname = (
                    str(metas[bi]["site"])
                    if (metas is not None and bi < len(metas) and "site" in metas[bi])
                    else "default"
                )
                h_acq = float(h_cpu[bi, ti])
                dh_acq = float(dh_cpu[bi, ti])
                p05_m = float(p05_cpu[bi]) if p05_cpu is not None else float(tide_stats["p05"])
                p95_m = float(p95_cpu[bi]) if p95_cpu is not None else float(tide_stats["p95"])

                interval = compute_supported_tide_interval(
                    h_acq,
                    dh_acq,
                    p05_m,
                    p95_m,
                    tide_support_by_site.get(sname, ()),
                    min_span_m=delta_min,
                    max_h_shift_m=0.50,
                    max_dh_dt_diff_mh=0.15,
                    slack_dh_dt_mh=slack_dh_dt_mh,
                )
                if interval is None:
                    cf_skipped_unsupported_total += 1
                    continue

                lo_b, hi_b = interval
                slack_span = (hi_b - lo_b) - delta_min
                if slack_span < 0.0:
                    cf_skipped_unsupported_total += 1
                    continue
                u1, u2 = float(rng.random()), float(rng.random())
                a_u, b_u = (u1, u2) if u1 <= u2 else (u2, u1)
                h_low = lo_b + a_u * slack_span
                h_high = hi_b - (1.0 - b_u) * slack_span
                if not (lo_b <= h_low < h_high <= hi_b and (h_high - h_low) >= delta_min):
                    cf_skipped_unsupported_total += 1
                    continue

                ts_pair, _tv_pair = encode_tide_state(
                    np.array([h_low, h_high], dtype=np.float64),
                    np.array([dh_acq, dh_acq], dtype=np.float64),
                    h_mean=h_mean,
                    h_std=h_std,
                    dh_dt_std=dh_dt_std,
                    p05=p05_m,
                    p95=p95_m,
                )
                s1_cf_list.append(s1[bi, ti])
                cf_b_idx_list.append(bi)
                tide_lo_list.append(ts_pair[0])
                tide_hi_list.append(ts_pair[1])
                mask_cf_list.append(s1_valid_t[bi, ti] & cc_t[bi])
                cf_eligible_total += 1

            if s1_cf_list:
                s1_cf = torch.stack(s1_cf_list, dim=0)
                tide_lo_t = torch.from_numpy(np.stack(tide_lo_list, axis=0)).to(
                    device=device, dtype=torch.float32
                )
                tide_hi_t = torch.from_numpy(np.stack(tide_hi_list, axis=0)).to(
                    device=device, dtype=torch.float32
                )
                mask_cf = torch.stack(mask_cf_list, dim=0)

                s2_cf_kwargs: Dict[str, torch.Tensor] = {}
                if s2_kwargs:
                    b_idx_t = torch.tensor(cf_b_idx_list, device=device, dtype=torch.long)
                    s2_cf_kwargs = {k: v.index_select(0, b_idx_t) for k, v in s2_kwargs.items()}

                with disable_stochastic_layers(model):
                    with autocast_context(device, enabled=amp_enabled):
                        if hasattr(model, "forward_inund_pair_fixed_image"):
                            z_lo, z_hi = model.forward_inund_pair_fixed_image(
                                s1_cf, tide_lo_t, tide_hi_t, **s2_cf_kwargs
                            )
                        else:
                            n_cf = s1_cf.shape[0]
                            s1_pair = torch.cat([s1_cf, s1_cf], dim=0).unsqueeze(1)
                            tide_pair = torch.cat([tide_lo_t, tide_hi_t], dim=0).unsqueeze(1)
                            s2_pair_kwargs = {
                                k: torch.cat([v, v], dim=0) for k, v in s2_cf_kwargs.items()
                            }
                            z_pair = model.forward_inund_only(
                                s1_pair, tide_pair, **s2_pair_kwargs
                            ).squeeze(1)
                            z_lo, z_hi = z_pair[:n_cf], z_pair[n_cf:]

                loss_cf, n_cf_px = compute_counterfactual_mono_loss(z_lo, z_hi, mask_cf)
                cf_px_total += int(n_cf_px)
                loss_cf_val = float(loss_cf.detach().item())
                loss = loss + eff_lambda_mono_cf * loss_cf

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss encountered: stats={stats}, loss_cf={loss_cf_val}"
            )
        if not loss.requires_grad:
            n_skipped_batches += 1
            continue

        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
        optimizer.step()

        totals["total"] += float(loss.detach().item())
        totals["inund"] += float(stats["inund"])
        totals["zone"] += float(stats["zone"])
        totals["hydro"] += float(stats["hydro"])
        totals["tide_aux"] += float(stats["tide_aux"])
        totals["mono"] += float(stats["mono"])
        totals["mono_cf"] += float(loss_cf_val)
        n_steps += 1

    if n_steps == 0:
        raise RuntimeError(
            "No valid training frames/gradients were processed in epoch "
            f"(n_skipped_batches={n_skipped_batches}); check train S1 frame coverage."
        )

    for k in totals:
        totals[k] /= float(n_steps)
    totals["mono_scale"] = float(mono_scale)
    totals["eff_lambda_mono_real"] = float(eff_lambda_mono_real)
    totals["eff_lambda_mono_cf"] = float(eff_lambda_mono_cf)
    totals["mono_real_pairs"] = float(mono_real_pairs_total)
    totals["mono_real_px"] = float(mono_real_px_total)
    totals["cf_eligible"] = float(cf_eligible_total)
    totals["cf_skipped_unsupported"] = float(cf_skipped_unsupported_total)
    totals["cf_px"] = float(cf_px_total)
    totals["n_steps"] = float(n_steps)
    totals["n_skipped_batches"] = float(n_skipped_batches)
    return totals

def run_experiment(
    cfg: Dict[str, Any],
    *,
    exp_name: Optional[str] = None,
    allow_cpu: bool = False,
) -> Dict[str, Any]:
    preset_id = validate_experiment_preset(cfg)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    runs_dir = Path(cfg["paths"]["runs_dir"])
    protocol = str(cfg["protocol"]).strip().lower()
    model_name = str(cfg["model"]["name"]).strip().lower()
    if model_name not in ALL_MODEL_NAMES:
        raise ValueError(f"Unsupported model={model_name!r}; expected one of {ALL_MODEL_NAMES}")

    train_sites, target_site, use_offshore_tide = _resolve_protocol_sites(
        processed_dir, protocol, cfg["sites"], cfg.get("target_site")
    )

    seed = int(cfg["train"]["seed"])
    is_deep = model_name in ALL_DEEP_MODEL_NAMES
    device = resolve_device(prefer="auto", allow_cpu=bool(allow_cpu or (not is_deep)))
    _set_all_seeds(seed, device)
    device_info = get_device_info(device)
    amp_enabled = bool(cfg["train"].get("amp_enabled", True)) and device.type in ("cuda", "xpu")

    git_hash = _get_short_git_hash()
    git_status_short = _get_git_status_short()
    git_dirty = len(git_status_short) > 0
    resolved_exp_name = exp_name or f"{protocol}_{preset_id or model_name}_s{seed}"
    run_dir = _make_run_dir(runs_dir, git_hash, resolved_exp_name)

    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (run_dir / "device_info.json").write_text(
        _dump_json_strict(device_info),
        encoding="utf-8",
    )

    if len(train_sites) == 1:
        train_stats = load_site_train_stats(processed_dir / train_sites[0])
    else:
        train_stats = compute_pooled_train_stats(processed_dir, train_sites)

    data_cfg = cfg["data"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["train"]
    eval_cfg = cfg["eval"]
    s2_qc = str(data_cfg["s2_qc_filter"])
    nw = int(data_cfg.get("num_workers", 0))
    pm = bool(data_cfg.get("pin_memory", False))
    cache_in_memory = bool(data_cfg.get("cache_in_memory", False))
    eval_seed = int(eval_cfg.get("eval_seed", 42))
    batch_size = int(train_cfg["batch_size"])
    eval_batch_size = int(train_cfg.get("eval_batch_size", batch_size))
    need_raw_s1_db = model_name in ("sar_zero_param", "sar_linear_stat")
    val_selection_metric = (
        "site_macro_val_selection_score" if len(train_sites) > 1 else "val_selection_score"
    )

    lambda_tide_aux = float(loss_cfg.get("lambda_tide_aux", 0.0))
    lambda_mono_real = _resolve_lambda_mono_real(loss_cfg)
    lambda_mono_cf = float(loss_cfg.get("lambda_mono_cf", 0.0))
    hydro_intertidal_weight = float(loss_cfg.get("hydro_intertidal_weight", 1.0))
    film_scope = str(cfg["model"].get("film_scope", "backbone_and_decoder"))
    s2_ref_train_policy = str(data_cfg.get("s2_ref_train_policy", "train_pool"))
    model_cfg_record: Dict[str, Any] = {
        "name": model_name,
        "pretrained": bool(cfg["model"].get("pretrained", True)),
        "freeze_backbone_bn": bool(cfg["model"].get("freeze_backbone_bn", True)),
        "fpn_channels": int(cfg["model"].get("fpn_channels", 128)),
        "tide_hidden": int(cfg["model"].get("tide_hidden", 64)),
        "use_tide_head": bool(lambda_tide_aux > 0.0) if model_name.startswith("sar_tdt_") else False,
        "film_scope": film_scope,
    }

    if is_deep:
        model_kwargs: Dict[str, Any] = {}
        if model_name.startswith("sar_tdt_"):
            model_kwargs["fpn_channels"] = model_cfg_record["fpn_channels"]
            model_kwargs["tide_hidden"] = model_cfg_record["tide_hidden"]
            model_kwargs["use_tide_head"] = model_cfg_record["use_tide_head"]
            model_kwargs["film_scope"] = film_scope
        elif model_name in (
            "tdt_ms_unified",
            "tdt_ms_s1_s2_no_tide",
            "tdt_ms_sar_only_tide",
            "tdt_ms_sar_only_no_tide",
        ):
            model_kwargs["tide_hidden"] = model_cfg_record["tide_hidden"]
            model_kwargs["film_scope"] = film_scope

        model: nn.Module = build_model(
            model_name,
            pretrained=model_cfg_record["pretrained"],
            freeze_backbone_bn=model_cfg_record["freeze_backbone_bn"],
            **model_kwargs,
        ).to(device)
        supports_s2_ref = bool(getattr(model, "supports_s2_ref", False))
        supports_s2_fallback = bool(getattr(model, "supports_s2_fallback", False))
        uses_tide_conditioning = bool(getattr(model, "uses_tide_conditioning", False))
        if hasattr(model, "use_s2"):
            model_cfg_record["use_s2"] = bool(getattr(model, "use_s2"))
        if hasattr(model, "use_tide"):
            model_cfg_record["use_tide"] = bool(getattr(model, "use_tide"))
        if hasattr(model, "use_s2_ref"):
            model_cfg_record["use_s2_ref"] = bool(getattr(model, "use_s2_ref"))
        if hasattr(model, "film_scope"):
            model_cfg_record["film_scope"] = str(getattr(model, "film_scope"))
        model_cfg_record["supports_s2_ref"] = supports_s2_ref
        model_cfg_record["supports_s2_fallback"] = supports_s2_fallback
        model_cfg_record["uses_tide_conditioning"] = uses_tide_conditioning
    else:
        supports_s2_ref = False
        supports_s2_fallback = False
        uses_tide_conditioning = model_name == "tide_only_stat"
        model_cfg_record["supports_s2_ref"] = False
        model_cfg_record["supports_s2_fallback"] = False
        model_cfg_record["uses_tide_conditioning"] = uses_tide_conditioning

    include_s2_ref = bool(supports_s2_ref)
    effective_s2_drop_prob = float(data_cfg.get("s2_drop_prob", 0.0)) if supports_s2_fallback else 0.0
    effective_s2_cutout_prob = float(data_cfg.get("s2_cutout_prob", 0.0)) if include_s2_ref else 0.0
    effective_s2_jitter_prob = float(data_cfg.get("s2_jitter_prob", 0.0)) if include_s2_ref else 0.0

    val_shared_cache = SiteArrayCache() if cache_in_memory else None
    ds_val_stack = TidalInundationDataset(
        processed_dir,
        train_sites,
        split="val",
        mode="temporal_stack",
        s2_qc_filter=s2_qc,
        use_offshore_tide=use_offshore_tide,
        stats=train_stats,
        temporal_stack_len=int(data_cfg["eval_stack_len"]),
        train_stack_sampling="deterministic",
        include_raw_s1_db=need_raw_s1_db,
        include_s2_ref=include_s2_ref,
        force_drop_s2=False,
        cache_in_memory=cache_in_memory,
        shared_cache=val_shared_cache,
        seed=eval_seed,
    )
    dl_val_stack = create_tidal_dataloader(
        ds_val_stack, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
    )

    history: List[Dict[str, Any]] = []
    best_epoch = 0
    best_val_score: Optional[float] = None
    best_val_static: Dict[str, Any] = {}
    best_val_guard: Optional[Dict[str, Any]] = None
    val_tide_guard_active = False
    val_tide_guard_passed: Optional[bool] = None
    guard_fallback_used = False
    fit_summary: Optional[Dict[str, Any]] = None
    best_ckpt_path = run_dir / "best.pt"

    if is_deep:
        n_params = int(sum(p.numel() for p in model.parameters()))
        n_trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        model_cfg_record["n_params"] = n_params

        train_stack_sampling = str(data_cfg.get("train_stack_sampling", "tide_stratified"))
        ds_train = TidalInundationDataset(
            processed_dir,
            train_sites,
            split="train",
            mode="temporal_stack",
            s2_qc_filter=s2_qc,
            use_offshore_tide=use_offshore_tide,
            stats=train_stats,
            temporal_stack_len=int(data_cfg["temporal_stack_len"]),
            train_stack_sampling=train_stack_sampling,
            include_s2_ref=include_s2_ref,
            force_drop_s2=False,
            s2_ref_train_policy=s2_ref_train_policy,
            s2_drop_prob=effective_s2_drop_prob,
            s2_cutout_prob=effective_s2_cutout_prob,
            s2_jitter_prob=effective_s2_jitter_prob,
            cache_in_memory=cache_in_memory,
            seed=seed,
        )
        train_tide_support_by_site = ds_train.get_train_tide_support_by_site()

        zone_weights = compute_train_zone_class_weights(
            processed_dir,
            train_sites,
            s2_qc_filter=s2_qc,
            power=float(loss_cfg.get("zone_weight_power", 0.5)),
            min_w=float(loss_cfg.get("zone_weight_min", 0.5)),
            max_w=float(loss_cfg.get("zone_weight_max", 5.0)),
        )

        mono_min_dh = float(data_cfg.get("mono_min_delta_h_m", 0.30))
        criterion = MultiTaskTidalLoss(
            lambda_inund=float(loss_cfg.get("lambda_inund", 1.0)),
            lambda_zone=float(loss_cfg.get("lambda_zone", 1.0)),
            lambda_hydro=float(loss_cfg.get("lambda_hydro", 1.0)),
            hydro_intertidal_weight=hydro_intertidal_weight,
            lambda_tide_aux=lambda_tide_aux,
            lambda_mono=lambda_mono_real,
            lambda_mono_cf=lambda_mono_cf,
            mono_min_delta_h_m=mono_min_dh,
            mono_real_eps=float(loss_cfg.get("mono_real_eps", 0.01)),
            mono_cross_phase_weight=float(loss_cfg.get("mono_cross_phase_weight", 0.0)),
            zone_class_weights=zone_weights,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg.get("weight_decay", 1.0e-2)),
        )
        epochs = int(train_cfg["epochs"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        patience = int(train_cfg.get("patience", 8))
        grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

        mono_active = (lambda_mono_real > 0.0) or (lambda_mono_cf > 0.0)
        mono_warmup_epochs = int(train_cfg.get("mono_warmup_epochs", 0))
        ckpt_min_epoch = (mono_warmup_epochs + 1) if (mono_warmup_epochs > 0) else 1

        val_tide_guard_enabled = bool(eval_cfg.get("val_tide_guard_enabled", False))
        val_tide_guard_max_mvr = float(eval_cfg.get("val_tide_guard_max_mvr", 0.05))
        val_tide_guard_active = (
            val_tide_guard_enabled
            and bool(getattr(model, "uses_tide_conditioning", False))
        )

        dl_val_single = None
        dl_val_single_sar_fallback = None
        val_astro_ref_by_site: Dict[str, Dict[str, float]] = {}
        if val_tide_guard_active:
            ds_val_single = TidalInundationDataset(
                processed_dir,
                train_sites,
                split="val",
                mode="single_frame",
                s2_qc_filter=s2_qc,
                use_offshore_tide=use_offshore_tide,
                stats=train_stats,
                include_s2_ref=include_s2_ref,
                force_drop_s2=False,
                cache_in_memory=cache_in_memory,
                shared_cache=val_shared_cache,
                seed=eval_seed,
            )
            dl_val_single = create_tidal_dataloader(
                ds_val_single, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
            )
            val_astro_ref_by_site = ds_val_single.get_astro_ref_by_site()
            if supports_s2_fallback:
                ds_val_single_sar = TidalInundationDataset(
                    processed_dir,
                    train_sites,
                    split="val",
                    mode="single_frame",
                    s2_qc_filter=s2_qc,
                    use_offshore_tide=use_offshore_tide,
                    stats=train_stats,
                    include_s2_ref=True,
                    force_drop_s2=True,
                    cache_in_memory=cache_in_memory,
                    shared_cache=val_shared_cache,
                    seed=eval_seed,
                )
                dl_val_single_sar_fallback = create_tidal_dataloader(
                    ds_val_single_sar,
                    batch_size=eval_batch_size,
                    shuffle=False,
                    num_workers=nw,
                    pin_memory=pm,
                )

        use_site_sampler = len(train_sites) > 1
        site_weights = ds_train.get_site_sample_weights() if use_site_sampler else None
        epochs_no_improve = 0
        best_fallback_score: Optional[float] = None
        best_fallback_epoch: int = 0
        best_fallback_val_static: Dict[str, Any] = {}
        best_fallback_guard: Optional[Dict[str, Any]] = None
        best_fallback_state: Optional[Dict[str, torch.Tensor]] = None

        def _save_best_ckpt(
            state_dict: Dict[str, Any],
            ep_idx: int,
            sel_score: float,
            guard_info: Optional[Dict[str, Any]],
            fallback_flag: bool,
        ) -> None:
            torch.save(
                {
                    "preset": preset_id,
                    "model_name": model_name,
                    "model_cfg": model_cfg_record,
                    "n_params": int(n_params),
                    "supports_s2_ref": bool(supports_s2_ref),
                    "supports_s2_fallback": bool(supports_s2_fallback),
                    "s2_ref_train_policy": s2_ref_train_policy if include_s2_ref else None,
                    "protocol": protocol,
                    "use_offshore_tide": bool(use_offshore_tide),
                    "train_sites": train_sites,
                    "target_site": target_site,
                    "epoch": int(ep_idx),
                    "val_selection_metric": val_selection_metric,
                    "val_selection_score": float(sel_score),
                    "val_tide_guard": guard_info,
                    "guard_fallback_used": bool(fallback_flag),
                    "model_state_dict": state_dict,
                    "zone_class_weights": zone_weights.cpu().tolist(),
                    "stats": _serialize_stats(train_stats),
                },
                best_ckpt_path,
            )

        for epoch in range(1, epochs + 1):
            ds_train.set_epoch(epoch - 1)
            if use_site_sampler and site_weights is not None:
                gen = torch.Generator()
                gen.manual_seed(seed + epoch)
                sampler = WeightedRandomSampler(
                    weights=site_weights,
                    num_samples=len(ds_train),
                    replacement=True,
                    generator=gen,
                )
                dl_train = create_tidal_dataloader(
                    ds_train,
                    batch_size=batch_size,
                    shuffle=False,
                    sampler=sampler,
                    num_workers=nw,
                    pin_memory=pm,
                )
            else:
                gen = torch.Generator()
                gen.manual_seed(seed + epoch)
                dl_train = create_tidal_dataloader(
                    ds_train,
                    batch_size=batch_size,
                    shuffle=True,
                    generator=gen,
                    num_workers=nw,
                    pin_memory=pm,
                )

            cf_rng = np.random.default_rng([seed, epoch, 991])
            train_stats_ep = _train_one_epoch(
                model,
                criterion,
                optimizer,
                dl_train,
                device,
                amp_enabled=amp_enabled,
                grad_clip_norm=grad_clip_norm,
                epoch=epoch,
                mono_warmup_epochs=mono_warmup_epochs,
                lambda_mono_real=lambda_mono_real,
                lambda_mono_cf=lambda_mono_cf,
                tide_stats=ds_train.tide_stats,
                tide_support_by_site=train_tide_support_by_site,
                cf_rng=cf_rng,
                mono_min_delta_h_m=mono_min_dh,
            )
            scheduler.step()

            val_static = evaluate_static_tasks(model, dl_val_stack, device, amp_enabled=amp_enabled)
            val_score = val_static.get(val_selection_metric)
            has_valid_score = (
                int(val_static.get("n_valid_samples", 0)) > 0
                and val_score is not None
                and math.isfinite(float(val_score))
            )

            eligible_for_ckpt = epoch >= ckpt_min_epoch
            val_guard_ep: Optional[Dict[str, Any]] = None
            if eligible_for_ckpt and val_tide_guard_active and dl_val_single is not None:
                guard_primary = evaluate_val_supported_tide_guard(
                    model,
                    dl_val_single,
                    device,
                    tide_stats=ds_train.tide_stats,
                    astro_ref_by_site=val_astro_ref_by_site,
                    tide_support_by_site=train_tide_support_by_site,
                    eps=float(eval_cfg.get("mvr_eps", 0.01)),
                    max_patches_per_site=int(eval_cfg.get("max_sweep_patches_per_site", 16)),
                    max_mvr=val_tide_guard_max_mvr,
                    amp_enabled=amp_enabled,
                    min_span_m=mono_min_dh,
                )
                if supports_s2_fallback and dl_val_single_sar_fallback is not None:
                    guard_sar = evaluate_val_supported_tide_guard(
                        model,
                        dl_val_single_sar_fallback,
                        device,
                        tide_stats=ds_train.tide_stats,
                        astro_ref_by_site=val_astro_ref_by_site,
                        tide_support_by_site=train_tide_support_by_site,
                        eps=float(eval_cfg.get("mvr_eps", 0.01)),
                        max_patches_per_site=int(eval_cfg.get("max_sweep_patches_per_site", 16)),
                        max_mvr=val_tide_guard_max_mvr,
                        amp_enabled=amp_enabled,
                        min_span_m=mono_min_dh,
                    )
                    has_nf = bool(
                        guard_primary.get("has_nonfinite_preds", False)
                        or guard_sar.get("has_nonfinite_preds", False)
                    )
                    n_nf_px = int(guard_primary.get("n_nonfinite_pred_px", 0)) + int(
                        guard_sar.get("n_nonfinite_pred_px", 0)
                    )
                    supported_modes = [
                        g for g in (guard_primary, guard_sar) if int(g.get("n_px", 0)) > 0
                    ]
                    dual_passed = bool(
                        (not has_nf)
                        and len(supported_modes) > 0
                        and all(bool(g.get("passed", False)) for g in supported_modes)
                    )
                    mvr_vals = [
                        float(g["sweep_mvr_any_step"])
                        for g in (guard_primary, guard_sar)
                        if g.get("sweep_mvr_any_step") is not None
                        and math.isfinite(float(g["sweep_mvr_any_step"]))
                    ]
                    val_guard_ep = {
                        "guard_mode": "dual_mode",
                        "guard_mask_mode": "transition_c1_c2",
                        "has_nonfinite_preds": has_nf,
                        "n_nonfinite_pred_px": n_nf_px,
                        "passed": dual_passed,
                        "max_mvr": float(val_tide_guard_max_mvr),
                        "sweep_mvr_any_step": max(mvr_vals) if mvr_vals else None,
                        "multisource": guard_primary,
                        "sar_only_fallback": guard_sar,
                    }
                else:
                    val_guard_ep = guard_primary

            history.append({
                "epoch": epoch,
                "eligible_for_ckpt": bool(eligible_for_ckpt),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_stats_ep,
                "val_n_valid_samples": int(val_static.get("n_valid_samples", 0)),
                "val_zone_mIoU": val_static["zone_mIoU"],
                "val_hydro_mae": val_static["hydro_mae"],
                "val_pooled_selection_score": val_static["val_selection_score"],
                "val_site_macro_selection_score": val_static["site_macro_val_selection_score"],
                "val_selection_score": val_score,
                "val_tide_guard": val_guard_ep,
            })

            if not eligible_for_ckpt:
                continue

            if val_tide_guard_active:
                guard_has_nonfinite = bool(
                    val_guard_ep is not None and val_guard_ep.get("has_nonfinite_preds", False)
                )
                improved_static = bool(
                    has_valid_score
                    and (not guard_has_nonfinite)
                    and (
                        best_fallback_score is None
                        or float(val_score) > best_fallback_score + 1e-8
                    )
                )
                if improved_static:
                    best_fallback_score = float(val_score)
                    best_fallback_epoch = epoch
                    best_fallback_val_static = val_static
                    best_fallback_guard = val_guard_ep
                    best_fallback_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

                guard_ok = bool(
                    (not guard_has_nonfinite)
                    and val_guard_ep is not None
                    and val_guard_ep.get("passed", False)
                )
                improved_guard = bool(
                    has_valid_score
                    and guard_ok
                    and (
                        best_val_score is None
                        or float(val_score) > best_val_score + 1e-8
                    )
                )
                if improved_guard:
                    best_val_score = float(val_score)
                    best_epoch = epoch
                    best_val_static = val_static
                    best_val_guard = val_guard_ep
                    _save_best_ckpt(
                        model.state_dict(), epoch, best_val_score, val_guard_ep, fallback_flag=False
                    )

                if improved_guard or improved_static:
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if patience > 0 and epochs_no_improve >= patience:
                        break
            else:
                if has_valid_score and (
                    best_val_score is None or float(val_score) > best_val_score + 1e-8
                ):
                    best_val_score = float(val_score)
                    best_epoch = epoch
                    best_val_static = val_static
                    epochs_no_improve = 0
                    _save_best_ckpt(
                        model.state_dict(), epoch, best_val_score, None, fallback_flag=False
                    )
                else:
                    epochs_no_improve += 1
                    if patience > 0 and epochs_no_improve >= patience:
                        break

        if val_tide_guard_active:
            if best_val_score is not None and best_ckpt_path.exists():
                val_tide_guard_passed = True
                guard_fallback_used = False
            elif best_fallback_state is not None and best_fallback_score is not None:
                best_val_score = best_fallback_score
                best_epoch = best_fallback_epoch
                best_val_static = best_fallback_val_static
                best_val_guard = best_fallback_guard
                val_tide_guard_passed = False
                guard_fallback_used = True
                _save_best_ckpt(
                    best_fallback_state,
                    best_epoch,
                    best_val_score,
                    best_val_guard,
                    fallback_flag=True,
                )

        if best_val_score is None or not best_ckpt_path.exists():
            raise RuntimeError(
                "Validation produced no finite valid selection score across all eligible epochs "
                f"(metric={val_selection_metric}, train_sites={train_sites}, ckpt_min_epoch={ckpt_min_epoch}); "
                "refusing to save or reload an unvalidated checkpoint."
            )

        synchronize_device(device)
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        base_cfg = cfg.get("baselines", {})
        if model_name == "sar_zero_param":
            zp_cfg = base_cfg.get("sar_zero_param", {})
            model = SARZeroParamRule(
                train_stats["s1_mean"],
                train_stats["s1_std"],
                vv_thr=float(zp_cfg.get("vv_thr", -16.0)),
                vh_thr=float(zp_cfg.get("vh_thr", -22.0)),
                scale=float(zp_cfg.get("scale", 2.0)),
            ).to(device)
            fit_summary = {"fitted": False, "baseline_kind": "zero_param_physical_rule"}
        else:
            ds_tr_single = TidalInundationDataset(
                processed_dir,
                train_sites,
                split="train",
                mode="single_frame",
                s2_qc_filter=s2_qc,
                use_offshore_tide=use_offshore_tide,
                stats=train_stats,
                include_raw_s1_db=need_raw_s1_db,
                seed=seed,
            )
            dl_tr_single = create_tidal_dataloader(
                ds_tr_single, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
            )
            if model_name == "sar_linear_stat":
                lin_cfg = base_cfg.get("sar_linear_stat", {})
                ds_tr_stack = TidalInundationDataset(
                    processed_dir,
                    train_sites,
                    split="train",
                    mode="temporal_stack",
                    s2_qc_filter=s2_qc,
                    use_offshore_tide=use_offshore_tide,
                    stats=train_stats,
                    temporal_stack_len=int(data_cfg["eval_stack_len"]),
                    train_stack_sampling="deterministic",
                    include_raw_s1_db=True,
                    seed=seed,
                )
                dl_tr_stack = create_tidal_dataloader(
                    ds_tr_stack, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
                )
                model = SARLinearBaseline(
                    train_stats["s1_mean"],
                    train_stats["s1_std"],
                    max_samples=int(lin_cfg.get("max_samples", 50000)),
                    seed=seed,
                )
                fit_summary = model.fit(dl_tr_single, dl_tr_stack)
                model = model.to(device)
            elif model_name == "tide_only_stat":
                model = TideOnlyLogisticBaseline(seed=seed)
                fit_summary = model.fit(dl_tr_single)
                model = model.to(device)
            else:
                raise ValueError(f"Unsupported non-deep baseline: {model_name!r}")

        best_val_static = evaluate_static_tasks(model, dl_val_stack, device, amp_enabled=False)
        best_val_score = best_val_static.get(val_selection_metric)
        val_tide_guard_enabled = bool(eval_cfg.get("val_tide_guard_enabled", False))
        val_tide_guard_max_mvr = float(eval_cfg.get("val_tide_guard_max_mvr", 0.05))
        val_tide_guard_active = (
            val_tide_guard_enabled
            and bool(getattr(model, "uses_tide_conditioning", False))
        )
        if val_tide_guard_active:
            ds_val_single = TidalInundationDataset(
                processed_dir,
                train_sites,
                split="val",
                mode="single_frame",
                s2_qc_filter=s2_qc,
                use_offshore_tide=use_offshore_tide,
                stats=train_stats,
                cache_in_memory=cache_in_memory,
                shared_cache=val_shared_cache,
                seed=eval_seed,
            )
            dl_val_single = create_tidal_dataloader(
                ds_val_single, batch_size=eval_batch_size, shuffle=False, num_workers=nw, pin_memory=pm
            )
            best_val_guard = evaluate_val_supported_tide_guard(
                model,
                dl_val_single,
                device,
                tide_stats=ds_tr_single.tide_stats,
                astro_ref_by_site=ds_val_single.get_astro_ref_by_site(),
                tide_support_by_site=ds_tr_single.get_train_tide_support_by_site(),
                eps=float(eval_cfg.get("mvr_eps", 0.01)),
                max_patches_per_site=int(eval_cfg.get("max_sweep_patches_per_site", 16)),
                max_mvr=val_tide_guard_max_mvr,
                amp_enabled=False,
                min_span_m=float(data_cfg.get("mono_min_delta_h_m", 0.30)),
            )
            if bool(best_val_guard.get("has_nonfinite_preds", False)):
                raise FloatingPointError(
                    f"Validation tide guard encountered non-finite predictions for {model_name}."
                )
            val_tide_guard_passed = bool(best_val_guard.get("passed", False))
            guard_fallback_used = not val_tide_guard_passed

        n_params = int(sum(p.numel() for p in model.parameters()))
        n_trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        model_cfg_record["n_params"] = n_params

        torch.save(
            {
                "preset": preset_id,
                "model_name": model_name,
                "model_cfg": model_cfg_record,
                "n_params": int(n_params),
                "supports_s2_ref": bool(supports_s2_ref),
                "supports_s2_fallback": bool(supports_s2_fallback),
                "s2_ref_train_policy": None,
                "protocol": protocol,
                "use_offshore_tide": bool(use_offshore_tide),
                "train_sites": train_sites,
                "target_site": target_site,
                "epoch": 0,
                "val_selection_metric": val_selection_metric,
                "val_selection_score": best_val_score,
                "val_tide_guard": best_val_guard,
                "guard_fallback_used": bool(guard_fallback_used),
                "model_state_dict": model.state_dict(),
                "fit_summary": fit_summary,
                "stats": _serialize_stats(train_stats),
            },
            best_ckpt_path,
        )

    eval_splits: Dict[str, Any] = {}
    eval_splits_s2_fallback: Optional[Dict[str, Any]] = {} if supports_s2_fallback else None
    eval_causal_tide_interventions: Optional[Dict[str, Any]] = (
        {} if bool(getattr(model, "uses_tide_conditioning", False)) else None
    )
    eval_splits_diagnostic: Dict[str, Any] = {}
    eval_amp = amp_enabled if is_deep else False

    eval_plan: List[Tuple[str, List[str], bool]] = (
        [("loso_test", [str(target_site)], True)]
        if protocol == "loso"
        else [("test_spatial", list(train_sites), use_offshore_tide), ("test_double", list(train_sites), use_offshore_tide)]
    )

    for sp_name, sp_sites, sp_offshore in eval_plan:
        eval_splits[sp_name] = _evaluate_split_bundle(
            model,
            processed_dir=processed_dir,
            eval_sites=sp_sites,
            split=sp_name,
            stats=train_stats,
            use_offshore_tide=sp_offshore,
            data_cfg=data_cfg,
            eval_cfg=eval_cfg,
            eval_batch_size=eval_batch_size,
            seed=eval_seed,
            device=device,
            amp_enabled=eval_amp,
            include_raw_s1_db=need_raw_s1_db,
            include_s2_ref=include_s2_ref,
            force_drop_s2=False,
        )

        if supports_s2_fallback and eval_splits_s2_fallback is not None:
            eval_splits_s2_fallback[sp_name] = _evaluate_split_bundle(
                model,
                processed_dir=processed_dir,
                eval_sites=sp_sites,
                split=sp_name,
                stats=train_stats,
                use_offshore_tide=sp_offshore,
                data_cfg=data_cfg,
                eval_cfg=eval_cfg,
                eval_batch_size=eval_batch_size,
                seed=eval_seed,
                device=device,
                amp_enabled=eval_amp,
                include_raw_s1_db=need_raw_s1_db,
                include_s2_ref=True,
                force_drop_s2=True,
            )

        if eval_causal_tide_interventions is not None:
            ds_int_single = TidalInundationDataset(
                processed_dir,
                sp_sites,
                split=sp_name,
                mode="single_frame",
                s2_qc_filter=s2_qc,
                use_offshore_tide=sp_offshore,
                stats=train_stats,
                include_raw_s1_db=need_raw_s1_db,
                include_s2_ref=include_s2_ref,
                force_drop_s2=False,
                cache_in_memory=cache_in_memory,
                seed=eval_seed,
            )
            dl_int_single = create_tidal_dataloader(
                ds_int_single,
                batch_size=eval_batch_size,
                shuffle=False,
                num_workers=nw,
                pin_memory=pm,
            )
            eval_causal_tide_interventions[sp_name] = evaluate_causal_tide_interventions(
                model,
                dl_int_single,
                device,
                tide_stats=ds_int_single.tide_stats,
                astro_ref_by_site=ds_int_single.get_astro_ref_by_site(),
                donor_summary=ds_int_single.get_donor_summary(),
                amp_enabled=eval_amp,
            )

    if protocol == "loso":
        assert target_site is not None
        lag_diag_res = _evaluate_split_bundle(
            model,
            processed_dir=processed_dir,
            eval_sites=[target_site],
            split="loso_test",
            stats=train_stats,
            use_offshore_tide=True,
            data_cfg=data_cfg,
            eval_cfg=eval_cfg,
            eval_batch_size=eval_batch_size,
            seed=eval_seed,
            device=device,
            amp_enabled=eval_amp,
            include_raw_s1_db=need_raw_s1_db,
            include_s2_ref=include_s2_ref,
            force_drop_s2=False,
            allow_loso_lag_sensitivity=True,
        )
        lag_diag_res["target_lag_informed_diagnostic"] = True
        lag_diag_res["diagnostic_note"] = (
            "Read-only fixed-cohort lag sensitivity: exact offshore donor table, evaluation masks, "
            "checkpoint, and offshore scaler held fixed; only raw input tide replaced with target effective tide."
        )
        eval_splits_diagnostic["loso_oracle_lag_sensitivity"] = lag_diag_res

    s2_refl_stats_record: Optional[Dict[str, Any]] = None
    if "s2_refl_mean" in train_stats and "s2_refl_std" in train_stats:
        s2_refl_stats_record = {
            "s2_refl_mean": np.asarray(train_stats["s2_refl_mean"], dtype=np.float32).tolist(),
            "s2_refl_std": np.asarray(train_stats["s2_refl_std"], dtype=np.float32).tolist(),
            "s2_refl_count": (
                np.asarray(train_stats["s2_refl_count"], dtype=np.int64).tolist()
                if "s2_refl_count" in train_stats
                else None
            ),
        }

    compute_footprint = _describe_model_compute_footprint(
        model_name,
        model,
        is_deep=is_deep,
        n_params=int(n_params),
        n_trainable_params=int(n_trainable_params),
    )
    schema_ver = (
        "tdt_ms_v1"
        if (model_name in MULTISOURCE_DEEP_MODEL_NAMES or include_s2_ref)
        else "tdt_sar_v1"
    )
    metrics = {
        "schema_version": schema_ver,
        "preset": preset_id,
        "model_name": model_name,
        "model_cfg": model_cfg_record,
        "n_params": int(n_params),
        "n_trainable_params": int(n_trainable_params),
        "approx_macs_or_encoder_count": compute_footprint,
        "is_deep_model": is_deep,
        "is_from_scratch_reference": bool(getattr(model, "is_from_scratch_reference", False)),
        "supports_zone": bool(getattr(model, "supports_zone", True)),
        "uses_tide_conditioning": bool(getattr(model, "uses_tide_conditioning", False)),
        "supports_s2_ref": bool(supports_s2_ref),
        "supports_s2_fallback": bool(supports_s2_fallback),
        "s2_ref_train_policy": s2_ref_train_policy if include_s2_ref else None,
        "s2_refl_stats": s2_refl_stats_record,
        "protocol": protocol,
        "train_sites": train_sites,
        "target_site": target_site,
        "use_offshore_tide": use_offshore_tide,
        "seed": seed,
        "eval_seed": eval_seed,
        "git_hash": git_hash,
        "git_dirty": git_dirty,
        "git_status_short": git_status_short,
        "run_dir": str(run_dir),
        "best_epoch": int(best_epoch),
        "val_selection_metric": val_selection_metric,
        "best_val_selection_score": best_val_score,
        "val_tide_guard_active": bool(val_tide_guard_active),
        "val_tide_guard_passed": val_tide_guard_passed,
        "guard_fallback_used": bool(guard_fallback_used),
        "val_tide_guard": best_val_guard,
        "val_static": best_val_static,
        "fit_summary": fit_summary,
        "eval_splits": eval_splits,
        "eval_splits_s2_fallback": eval_splits_s2_fallback,
        "eval_causal_tide_interventions": eval_causal_tide_interventions,
        "eval_splits_diagnostic": eval_splits_diagnostic,
        "device_info": device_info,
    }

    (run_dir / "history.json").write_text(
        _dump_json_strict(history), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        _dump_json_strict(metrics), encoding="utf-8"
    )

    empty_device_cache(device)
    return metrics

def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate Unified TDT-Net and baseline models.")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config (defaults to configs/train.yaml).",
    )
    parser.add_argument(
        "--preset",
        default=None,
        choices=tuple(EXPERIMENT_PRESETS.keys()),
        help="Locked official multi-source ablation experiment ID (overrides & enforces model/S2/mono contract)",
    )
    parser.add_argument("--model", default=None, choices=ALL_MODEL_NAMES, help="Model or baseline name")
    parser.add_argument(
        "--film_scope",
        default=None,
        choices=VALID_FILM_SCOPES,
        help="FiLM scope for SAROnlyTDTNet (backbone_and_decoder | decoder_inund_only)",
    )
    parser.add_argument("--protocol", default=None, choices=VALID_PROTOCOLS, help="pooled | single_site | loso")
    parser.add_argument("--sites", nargs="+", default=None, help="Study site names")
    parser.add_argument("--target_site", default=None, help="Held-out target site for LOSO protocol")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--eval_seed", type=int, default=None, help="Fixed deterministic eval seed")
    parser.add_argument("--epochs", type=int, default=None, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Training batch size")
    parser.add_argument("--lr", type=float, default=None, help="Initial learning rate")
    parser.add_argument("--lambda_inund", type=float, default=None, help="Dynamic inundation loss weight")
    parser.add_argument("--hydro_intertidal_weight", type=float, default=None, help="Intertidal C1|C2 hydroperiod loss weight")
    parser.add_argument("--lambda_mono_real", type=float, default=None, help="Real-pair monotonicity loss weight")
    parser.add_argument("--lambda_mono_cf", type=float, default=None, help="Counterfactual monotonicity loss weight")
    parser.add_argument("--mono_warmup_epochs", type=int, default=None, help="Linear monotonicity warmup epochs")
    parser.add_argument(
        "--s2_ref_train_policy",
        default=None,
        choices=VALID_S2_REF_TRAIN_POLICIES,
        help="Training S2 reference sampling policy (train_pool | eval_ref_only)",
    )
    parser.add_argument("--s2_drop_prob", type=float, default=None, help="Train-time S2 modality dropout probability")
    parser.add_argument("--s2_cutout_prob", type=float, default=None, help="Train-time S2 cloud cutout probability")
    parser.add_argument("--s2_jitter_prob", type=float, default=None, help="Train-time S2 radiometric jitter probability")
    parser.add_argument("--cache_in_memory", action="store_true", help="Enable shared read-only RAM dataset cache")
    parser.add_argument(
        "--disable_val_tide_guard",
        action="store_true",
        help="Disable source-val support-constrained tide sweep guard during checkpoint selection",
    )
    parser.add_argument("--exp_name", default=None, help="Experiment suffix for runs/ directory")
    parser.add_argument("--processed_dir", default=None, help="Override processed dataset Zarr directory")
    parser.add_argument("--runs_dir", default=None, help="Override runs output directory")
    parser.add_argument("--allow_cpu", action="store_true", help="Allow CPU fallback when no GPU is present")
    parser.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet pretrained encoder weights")
    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)

    cfg_path_str = args.config if args.config else ("configs/train.yaml" if args.preset is not None else "configs/train.yaml")
    cfg = load_train_config(Path(cfg_path_str))
    if args.preset is not None:
        spec = EXPERIMENT_PRESETS[args.preset]
        if (
            args.film_scope is not None
            and spec["model_name"].startswith("tdt_ms_")
            and str(args.film_scope).strip().lower() != "decoder_inund_only"
        ):
            raise ValueError(
                f"--preset {args.preset!r} locks film_scope='decoder_inund_only', conflicting with --film_scope {args.film_scope!r}"
            )
        if args.model is not None and str(args.model).strip().lower() != spec["model_name"]:
            raise ValueError(
                f"--preset {args.preset!r} locks model={spec['model_name']!r}, conflicting with --model {args.model!r}"
            )
        if args.s2_drop_prob is not None and not math.isclose(
            float(args.s2_drop_prob), float(spec["s2_drop_prob"]), abs_tol=1e-9
        ):
            raise ValueError(
                f"--preset {args.preset!r} locks s2_drop_prob={spec['s2_drop_prob']}, "
                f"conflicting with --s2_drop_prob {args.s2_drop_prob}"
            )
        if args.lambda_mono_real is not None and not math.isclose(
            float(args.lambda_mono_real), float(spec["lambda_mono_real"]), abs_tol=1e-9
        ):
            raise ValueError(
                f"--preset {args.preset!r} locks lambda_mono_real={spec['lambda_mono_real']}, "
                f"conflicting with --lambda_mono_real {args.lambda_mono_real}"
            )
        if args.lambda_mono_cf is not None and not math.isclose(
            float(args.lambda_mono_cf), float(spec["lambda_mono_cf"]), abs_tol=1e-9
        ):
            raise ValueError(
                f"--preset {args.preset!r} locks lambda_mono_cf={spec['lambda_mono_cf']}, "
                f"conflicting with --lambda_mono_cf {args.lambda_mono_cf}"
            )
        cfg = apply_experiment_preset(cfg, args.preset)
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.film_scope is not None:
        cfg["model"]["film_scope"] = str(args.film_scope)
    if args.protocol is not None:
        cfg["protocol"] = args.protocol
    if args.sites is not None:
        cfg["sites"] = list(args.sites)
    if args.target_site is not None:
        cfg["target_site"] = args.target_site
    if args.seed is not None:
        cfg["train"]["seed"] = int(args.seed)
    if args.eval_seed is not None:
        cfg["eval"]["eval_seed"] = int(args.eval_seed)
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.lambda_inund is not None:
        cfg["loss"]["lambda_inund"] = float(args.lambda_inund)
    if args.hydro_intertidal_weight is not None:
        cfg["loss"]["hydro_intertidal_weight"] = float(args.hydro_intertidal_weight)
    if args.lambda_mono_real is not None:
        cfg["loss"]["lambda_mono_real"] = float(args.lambda_mono_real)
        cfg["loss"]["lambda_mono"] = float(args.lambda_mono_real)
    if args.lambda_mono_cf is not None:
        cfg["loss"]["lambda_mono_cf"] = float(args.lambda_mono_cf)
    if args.mono_warmup_epochs is not None:
        cfg["train"]["mono_warmup_epochs"] = int(args.mono_warmup_epochs)
    if args.s2_ref_train_policy is not None:
        cfg["data"]["s2_ref_train_policy"] = str(args.s2_ref_train_policy)
    if args.s2_drop_prob is not None:
        cfg["data"]["s2_drop_prob"] = float(args.s2_drop_prob)
    if args.s2_cutout_prob is not None:
        cfg["data"]["s2_cutout_prob"] = float(args.s2_cutout_prob)
    if args.s2_jitter_prob is not None:
        cfg["data"]["s2_jitter_prob"] = float(args.s2_jitter_prob)
    if args.cache_in_memory:
        cfg["data"]["cache_in_memory"] = True
    if args.disable_val_tide_guard:
        cfg["eval"]["val_tide_guard_enabled"] = False
    if args.processed_dir is not None:
        cfg["paths"]["processed_dir"] = str(args.processed_dir)
    if args.runs_dir is not None:
        cfg["paths"]["runs_dir"] = str(args.runs_dir)
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False

    metrics = run_experiment(cfg, exp_name=args.exp_name, allow_cpu=bool(args.allow_cpu))
    print(
        json.dumps(
            {
                "run_dir": metrics["run_dir"],
                "model_name": metrics["model_name"],
                "protocol": metrics["protocol"],
                "best_epoch": metrics["best_epoch"],
                "best_val_selection_score": metrics["best_val_selection_score"],
                "eval_splits": list(metrics["eval_splits"].keys()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
