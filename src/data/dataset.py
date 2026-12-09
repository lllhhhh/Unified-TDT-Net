"""PyTorch Dataset and DataLoader utilities for multi-source and SAR-only training."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
import zarr

from src.data.labels import (
    IGNORE_INDEX,
    S1_NODATA_INT16,
    S2_REFL_NODATA_INT16,
    ZONE_NAMES,
    decode_s1_db_and_valid,
    decode_s2_refl_and_valid,
    encode_tide_state,
    is_same_phase_or_both_slack,
)

VALID_SPLITS = ("train", "val", "test_double", "test_spatial", "loso_train", "loso_test")
VALID_MODES = ("single_frame", "mono_pair", "temporal_stack")
VALID_S2_QC_FILTERS = ("usable", "clean_only")
VALID_STACK_SAMPLINGS = ("deterministic", "tide_stratified")
VALID_S2_REF_TRAIN_POLICIES = ("train_pool", "eval_ref_only")

def _canonical_site_key(processed_dir: Path, site_ref: str) -> str:
    return os.path.normcase(str((processed_dir / str(site_ref)).resolve()))

def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, copy=True)
    out.setflags(write=False)
    return out

SiteCacheKey = Tuple[str, str, str, str, str, bool, bool]

class SiteArrayCache:

    def __init__(self) -> None:
        self._entries: Dict[SiteCacheKey, Dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def keys(self) -> Any:
        return self._entries.keys()

    def get(self, key: SiteCacheKey) -> Optional[Dict[str, Any]]:
        return self._entries.get(key)

    def get_or_load(
        self,
        key: SiteCacheKey,
        loader: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        entry = self._entries.get(key)
        if entry is None:
            entry = loader()
            self._entries[key] = entry
        return entry

    def clear(self) -> None:
        self._entries.clear()

def load_site_train_stats(site_dir: Union[str, Path]) -> Dict[str, Any]:
    resolved_dir = Path(site_dir).resolve()
    stats_path = resolved_dir / "train_stats.npz"
    if not stats_path.exists():
        raise FileNotFoundError(f"train_stats.npz not found: {stats_path}")
    with np.load(stats_path) as d:
        out: Dict[str, Any] = {
            "sites": [resolved_dir.name],
            "s1_sum": np.asarray(d["s1_sum"], dtype=np.float64),
            "s1_sum_sq": np.asarray(d["s1_sum_sq"], dtype=np.float64),
            "s1_count": np.asarray(d["s1_count"], dtype=np.int64),
            "s1_mean": np.asarray(d["s1_mean"], dtype=np.float32),
            "s1_std": np.asarray(d["s1_std"], dtype=np.float32),
            "s2_sum": np.asarray(d["s2_sum"], dtype=np.float64),
            "s2_sum_sq": np.asarray(d["s2_sum_sq"], dtype=np.float64),
            "s2_count": np.asarray(d["s2_count"], dtype=np.int64),
            "s2_mean": np.asarray(d["s2_mean"], dtype=np.float32),
            "s2_std": np.asarray(d["s2_std"], dtype=np.float32),
            "effective": {
                "h_mean": float(d["h_mean"]),
                "h_std": float(d["h_std"]),
                "dh_dt_std": float(d["dh_dt_std"]),
                "p05": float(d["p05"]),
                "p95": float(d["p95"]),
            },
            "offshore": {
                "h_mean": float(d["h_mean_offshore"]),
                "h_std": float(d["h_std_offshore"]),
                "dh_dt_std": float(d["dh_dt_std_offshore"]),
                "p05": float(d["p05_offshore"]),
                "p95": float(d["p95_offshore"]),
            },
            "tide_eff_h_samples": np.asarray(d["tide_eff_h_samples"], dtype=np.float64),
            "tide_eff_dh_dt_samples": np.asarray(d["tide_eff_dh_dt_samples"], dtype=np.float64),
            "tide_off_h_samples": np.asarray(d["tide_off_h_samples"], dtype=np.float64),
            "tide_off_dh_dt_samples": np.asarray(d["tide_off_dh_dt_samples"], dtype=np.float64),
        }
        if "s2_refl_sum" in d.files:
            out["s2_refl_sum"] = np.asarray(d["s2_refl_sum"], dtype=np.float64)
            out["s2_refl_sum_sq"] = np.asarray(d["s2_refl_sum_sq"], dtype=np.float64)
            out["s2_refl_count"] = np.asarray(d["s2_refl_count"], dtype=np.int64)
            out["s2_refl_mean"] = np.asarray(d["s2_refl_mean"], dtype=np.float32)
            out["s2_refl_std"] = np.maximum(
                np.asarray(d["s2_refl_std"], dtype=np.float32), np.float32(1e-4)
            )
        return out

def _summarize_pooled_tide(
    h_chunks: List[np.ndarray], dh_chunks: List[np.ndarray]
) -> Dict[str, float]:
    h_all = np.concatenate(h_chunks) if h_chunks else np.zeros((0,), dtype=np.float64)
    dh_all = np.concatenate(dh_chunks) if dh_chunks else np.zeros((0,), dtype=np.float64)
    h_v = h_all[np.isfinite(h_all)]
    dh_v = dh_all[np.isfinite(dh_all)]
    if h_v.size > 0:
        h_mean = float(np.mean(h_v))
        h_std = float(np.std(h_v))
        p05 = float(np.percentile(h_v, 5))
        p95 = float(np.percentile(h_v, 95))
    else:
        h_mean, h_std, p05, p95 = 0.0, 1.0, -1.0, 1.0
    dh_std = float(np.std(dh_v)) if dh_v.size > 0 else 1.0
    return {
        "h_mean": h_mean,
        "h_std": h_std,
        "dh_dt_std": dh_std,
        "p05": p05,
        "p95": p95,
    }

def aggregate_train_stats(
    stats_or_dir: Union[Sequence[Dict[str, Any]], str, Path],
    train_sites: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    site_stats_list: List[Dict[str, Any]]
    site_names_out: List[str] = []

    if train_sites is not None or isinstance(stats_or_dir, (str, Path)):
        if train_sites is None:
            raise ValueError("train_sites must be provided when first argument is a directory path.")
        site_list = [str(s) for s in train_sites]
        if not site_list:
            raise ValueError("train_sites must be a non-empty sequence.")
        base = Path(stats_or_dir)
        site_stats_list = [load_site_train_stats(base / sname) for sname in site_list]
        site_names_out = [(base / sname).resolve().name for sname in site_list]
    else:
        site_stats_list = list(stats_or_dir)
        if not site_stats_list:
            raise ValueError("site_stats_list must be non-empty.")
        for st in site_stats_list:
            for sn in (st.get("sites") or []):
                site_names_out.append(str(sn))

    s1_sum = np.zeros(2, dtype=np.float64)
    s1_sum_sq = np.zeros(2, dtype=np.float64)
    s1_count = np.zeros(2, dtype=np.int64)
    s2_sum: Optional[np.ndarray] = None
    s2_sum_sq: Optional[np.ndarray] = None
    s2_count: Optional[np.ndarray] = None

    has_s2_refl_flags = ["s2_refl_sum" in st for st in site_stats_list]
    if any(has_s2_refl_flags) and not all(has_s2_refl_flags):
        raise ValueError(
            "Cannot aggregate mixed legacy and multi-source multi-source train_stats: some sites lack `s2_refl_sum`."
        )
    has_s2_refl = all(has_s2_refl_flags)
    s2_refl_sum: Optional[np.ndarray] = None
    s2_refl_sum_sq: Optional[np.ndarray] = None
    s2_refl_count: Optional[np.ndarray] = None

    eff_h_chunks: List[np.ndarray] = []
    eff_dh_chunks: List[np.ndarray] = []
    off_h_chunks: List[np.ndarray] = []
    off_dh_chunks: List[np.ndarray] = []

    for st in site_stats_list:
        s1_sum += np.asarray(st["s1_sum"], dtype=np.float64)
        s1_sum_sq += np.asarray(st["s1_sum_sq"], dtype=np.float64)
        s1_count += np.asarray(st["s1_count"], dtype=np.int64)

        st_s2_sum = np.asarray(st["s2_sum"], dtype=np.float64)
        st_s2_sq = np.asarray(st["s2_sum_sq"], dtype=np.float64)
        st_s2_cnt = np.asarray(st["s2_count"], dtype=np.int64)
        if s2_sum is None:
            s2_sum = np.zeros_like(st_s2_sum, dtype=np.float64)
            s2_sum_sq = np.zeros_like(st_s2_sq, dtype=np.float64)
            s2_count = np.zeros_like(st_s2_cnt, dtype=np.int64)
        s2_sum += st_s2_sum
        s2_sum_sq += st_s2_sq
        s2_count += st_s2_cnt

        if has_s2_refl:
            r_sum = np.asarray(st["s2_refl_sum"], dtype=np.float64)
            r_sq = np.asarray(st["s2_refl_sum_sq"], dtype=np.float64)
            r_cnt = np.asarray(st["s2_refl_count"], dtype=np.int64)
            if s2_refl_sum is None:
                s2_refl_sum = np.zeros_like(r_sum, dtype=np.float64)
                s2_refl_sum_sq = np.zeros_like(r_sq, dtype=np.float64)
                s2_refl_count = np.zeros_like(r_cnt, dtype=np.int64)
            s2_refl_sum += r_sum
            s2_refl_sum_sq += r_sq
            s2_refl_count += r_cnt

        if "tide_eff_h_samples" in st:
            eff_h_chunks.append(np.asarray(st["tide_eff_h_samples"], dtype=np.float64))
        if "tide_eff_dh_dt_samples" in st:
            eff_dh_chunks.append(np.asarray(st["tide_eff_dh_dt_samples"], dtype=np.float64))
        if "tide_off_h_samples" in st:
            off_h_chunks.append(np.asarray(st["tide_off_h_samples"], dtype=np.float64))
        if "tide_off_dh_dt_samples" in st:
            off_dh_chunks.append(np.asarray(st["tide_off_dh_dt_samples"], dtype=np.float64))

    s1_mean = np.where(s1_count > 0, s1_sum / np.maximum(s1_count, 1), 0.0)
    s1_var = np.where(
        s1_count > 0, np.maximum(s1_sum_sq / np.maximum(s1_count, 1) - s1_mean ** 2, 0.0), 1.0
    )
    s1_std = np.sqrt(s1_var)

    assert s2_sum is not None and s2_sum_sq is not None and s2_count is not None
    s2_mean = np.where(s2_count > 0, s2_sum / np.maximum(s2_count, 1), 0.0)
    s2_var = np.where(
        s2_count > 0, np.maximum(s2_sum_sq / np.maximum(s2_count, 1) - s2_mean ** 2, 0.0), 1.0
    )
    s2_std = np.sqrt(s2_var)

    out: Dict[str, Any] = {
        "sites": site_names_out,
        "s1_sum": s1_sum,
        "s1_sum_sq": s1_sum_sq,
        "s1_count": s1_count,
        "s1_mean": s1_mean.astype(np.float32),
        "s1_std": s1_std.astype(np.float32),
        "s2_sum": s2_sum,
        "s2_sum_sq": s2_sum_sq,
        "s2_count": s2_count,
        "s2_mean": s2_mean.astype(np.float32),
        "s2_std": s2_std.astype(np.float32),
        "effective": _summarize_pooled_tide(eff_h_chunks, eff_dh_chunks),
        "offshore": _summarize_pooled_tide(off_h_chunks, off_dh_chunks),
    }

    if has_s2_refl:
        assert s2_refl_sum is not None and s2_refl_sum_sq is not None and s2_refl_count is not None
        if np.any(s2_refl_count <= 0):
            raise ValueError(
                f"Pooled `s2_refl_count` has non-positive channel count(s): {s2_refl_count.tolist()}."
            )
        s2_refl_mean = s2_refl_sum / s2_refl_count.astype(np.float64)
        s2_refl_var = np.maximum(
            s2_refl_sum_sq / s2_refl_count.astype(np.float64) - s2_refl_mean ** 2, 0.0
        )
        s2_refl_std = np.maximum(np.sqrt(s2_refl_var), 1e-4)
        out["s2_refl_sum"] = s2_refl_sum
        out["s2_refl_sum_sq"] = s2_refl_sum_sq
        out["s2_refl_count"] = s2_refl_count
        out["s2_refl_mean"] = s2_refl_mean.astype(np.float32)
        out["s2_refl_std"] = s2_refl_std.astype(np.float32)

    return out

def compute_pooled_train_stats(
    processed_dir: Union[str, Path],
    train_sites: Sequence[str],
) -> Dict[str, Any]:
    return aggregate_train_stats(processed_dir, train_sites)

class TidalInundationDataset(Dataset):

    def __init__(
        self,
        processed_dir: Union[str, Path],
        sites: Union[str, Sequence[str]],
        *,
        split: str = "train",
        mode: str = "single_frame",
        s2_qc_filter: str = "usable",
        include_static_canopy_prior: bool = False,
        allow_optical_prior_ablation: bool = False,
        use_offshore_tide: Optional[bool] = None,
        stats: Optional[Dict[str, Any]] = None,
        train_sites: Optional[Sequence[str]] = None,
        temporal_stack_len: int = 8,
        mono_min_delta_h_m: float = 0.30,
        slack_dh_dt_mh: float = 0.08,
        norm_clip: float = 5.0,
        seed: int = 42,
        max_mono_pairs_per_patch: Optional[int] = None,
        train_stack_sampling: str = "deterministic",
        include_raw_s1_db: bool = False,
        cache_in_memory: bool = False,
        shared_cache: Optional[SiteArrayCache] = None,
        include_s2_ref: bool = False,
        force_drop_s2: bool = False,
        s2_ref_train_policy: str = "train_pool",
        s2_drop_prob: float = 0.0,
        s2_cutout_prob: float = 0.0,
        s2_jitter_prob: float = 0.0,
        allow_loso_lag_sensitivity: bool = False,
        allowed_s1_indices_by_site: Optional[Dict[str, Sequence[int]]] = None,
    ) -> None:
        super().__init__()
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split={split!r}; expected one of {VALID_SPLITS}")
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_MODES}")
        if s2_qc_filter not in VALID_S2_QC_FILTERS:
            raise ValueError(
                f"Unsupported s2_qc_filter={s2_qc_filter!r}; expected one of {VALID_S2_QC_FILTERS}"
            )
        if train_stack_sampling not in VALID_STACK_SAMPLINGS:
            raise ValueError(
                f"Unsupported train_stack_sampling={train_stack_sampling!r}; "
                f"expected one of {VALID_STACK_SAMPLINGS}"
            )
        if s2_ref_train_policy not in VALID_S2_REF_TRAIN_POLICIES:
            raise ValueError(
                f"Unsupported s2_ref_train_policy={s2_ref_train_policy!r}; "
                f"expected one of {VALID_S2_REF_TRAIN_POLICIES}"
            )
        if temporal_stack_len <= 0:
            raise ValueError(f"temporal_stack_len must be > 0, got {temporal_stack_len}")
        for pname, pval in (
            ("s2_drop_prob", s2_drop_prob),
            ("s2_cutout_prob", s2_cutout_prob),
            ("s2_jitter_prob", s2_jitter_prob),
        ):
            if not (0.0 <= float(pval) <= 1.0):
                raise ValueError(f"{pname} must be in [0.0, 1.0], got {pval}")
        if allow_loso_lag_sensitivity and split != "loso_test":
            raise ValueError(
                f"allow_loso_lag_sensitivity=True is only permitted for split='loso_test', got {split!r}."
            )

        self.processed_dir = Path(processed_dir)
        self.site_names = [sites] if isinstance(sites, str) else [str(s) for s in sites]
        if not self.site_names:
            raise ValueError("sites must be non-empty.")

        self.split = split
        self.mode = mode
        self.s2_qc_filter = s2_qc_filter
        self.include_static_canopy_prior = bool(include_static_canopy_prior)
        self.allow_optical_prior_ablation = bool(allow_optical_prior_ablation)
        self.use_offshore_tide = (
            split in ("loso_train", "loso_test")
            if use_offshore_tide is None
            else bool(use_offshore_tide)
        )
        self.temporal_stack_len = int(temporal_stack_len)
        self.mono_min_delta_h_m = float(mono_min_delta_h_m)
        self.slack_dh_dt_mh = float(slack_dh_dt_mh)
        self.norm_clip = float(norm_clip)
        self.seed = int(seed)
        self.max_mono_pairs_per_patch = max_mono_pairs_per_patch
        self.train_stack_sampling = str(train_stack_sampling)
        self.include_raw_s1_db = bool(include_raw_s1_db)
        self.cache_in_memory = bool(cache_in_memory)
        self.include_s2_ref = bool(include_s2_ref)
        self.force_drop_s2 = bool(force_drop_s2)
        self.s2_ref_train_policy = str(s2_ref_train_policy)
        self.allow_loso_lag_sensitivity = bool(allow_loso_lag_sensitivity)
        self.allowed_s1_indices_by_site: Optional[Dict[str, set]] = (
            {str(k): {int(i) for i in v} for k, v in allowed_s1_indices_by_site.items()}
            if allowed_s1_indices_by_site is not None
            else None
        )
        is_train_split = split in ("train", "loso_train")
        self.s2_drop_prob = float(s2_drop_prob) if is_train_split else 0.0
        self.s2_cutout_prob = float(s2_cutout_prob) if is_train_split else 0.0
        self.s2_jitter_prob = float(s2_jitter_prob) if is_train_split else 0.0
        self._array_cache: Optional[SiteArrayCache] = (
            (shared_cache if shared_cache is not None else SiteArrayCache())
            if self.cache_in_memory
            else None
        )
        self._epoch: int = 0

        if self.include_static_canopy_prior:
            if split == "loso_test":
                raise ValueError(
                    "LOSO leakage blocked: `include_static_canopy_prior=True` is prohibited on "
                    "`loso_test` because `static_canopy_prior` uses the target site's S2 scenes."
                )
            if split != "test_double":
                if not self.allow_optical_prior_ablation:
                    raise ValueError(
                        f"Optical-label circularity guard on split={split!r}: `static_canopy_prior` "
                        "shares S2 source scenes with static labels. Pass "
                        "`allow_optical_prior_ablation=True` explicitly for optical-oracle ablations only."
                    )
                warnings.warn(
                    f"Using `static_canopy_prior` on split={split!r} (optical-oracle ablation): "
                    "shares train_time S2 source scenes with static reference labels.",
                    UserWarning,
                    stacklevel=2,
                )

        if split == "loso_test":
            if not self.use_offshore_tide:
                raise ValueError(
                    "LOSO leakage blocked: `split='loso_test'` requires `use_offshore_tide=True` "
                    "(cannot read target-site-fitted effective tidal lag)."
                )
            target_keys = {_canonical_site_key(self.processed_dir, s) for s in self.site_names}
            if stats is not None:
                raw_sites = stats.get("sites")
                if not isinstance(raw_sites, (list, tuple, set)) or len(raw_sites) == 0:
                    raise ValueError(
                        "LOSO leakage blocked: explicit `stats` for `loso_test` must include a "
                        "non-empty `sites` list naming the training source sites."
                    )
                stats_keys = {_canonical_site_key(self.processed_dir, str(s)) for s in raw_sites}
                overlap = stats_keys.intersection(target_keys)
                if overlap:
                    raise ValueError(
                        f"LOSO leakage blocked: provided stats overlap target site(s) {sorted(overlap)}."
                    )
                self.stats = stats
            elif train_sites is not None:
                tr_list = [str(s) for s in train_sites]
                if not tr_list:
                    raise ValueError("train_sites must be non-empty for `loso_test`.")
                tr_keys = {_canonical_site_key(self.processed_dir, s) for s in tr_list}
                overlap = tr_keys.intersection(target_keys)
                if overlap:
                    raise ValueError(
                        f"LOSO leakage blocked: train_sites overlap target site(s) {sorted(overlap)}."
                    )
                self.stats = compute_pooled_train_stats(self.processed_dir, tr_list)
            else:
                raise ValueError(
                    "split='loso_test' requires explicit `stats` or `train_sites` "
                    "(never reads target site's own train_stats.npz)."
                )
        elif stats is not None:
            self.stats = stats
        elif train_sites is not None:
            self.stats = compute_pooled_train_stats(self.processed_dir, train_sites)
        elif len(self.site_names) == 1:
            self.stats = load_site_train_stats(self.processed_dir / self.site_names[0])
        else:
            self.stats = compute_pooled_train_stats(self.processed_dir, self.site_names)

        self.s1_mean = np.asarray(self.stats["s1_mean"], dtype=np.float32)
        self.s1_std = np.maximum(np.asarray(self.stats["s1_std"], dtype=np.float32), np.float32(1e-6))
        tide_key = "offshore" if self.use_offshore_tide else "effective"
        self.tide_stats = self.stats[tide_key]

        self.s2_refl_mean: Optional[np.ndarray] = None
        self.s2_refl_std: Optional[np.ndarray] = None
        if self.include_s2_ref:
            if "s2_refl_mean" not in self.stats or "s2_refl_std" not in self.stats:
                raise ValueError(
                    "include_s2_ref=True requires `s2_refl_mean` and `s2_refl_std` in train_stats "
                    "(rebuild dataset with configs/dataset.yaml)."
                )
            if "s2_refl_count" in self.stats:
                rcnt = np.asarray(self.stats["s2_refl_count"], dtype=np.int64)
                if rcnt.shape != (6,) or np.any(rcnt <= 0):
                    raise ValueError(
                        f"Invalid `s2_refl_count` in train_stats: {rcnt.tolist()}; expected 6 positive counts."
                    )
            rmean = np.asarray(self.stats["s2_refl_mean"], dtype=np.float32)
            rstd = np.asarray(self.stats["s2_refl_std"], dtype=np.float32)
            if rmean.shape != (6,) or rstd.shape != (6,) or not (
                np.all(np.isfinite(rmean)) and np.all(np.isfinite(rstd))
            ):
                raise ValueError("`s2_refl_mean` and `s2_refl_std` must be finite 6-element float arrays.")
            self.s2_refl_mean = rmean
            self.s2_refl_std = np.maximum(rstd, np.float32(1e-4))

        self._site_handles: Dict[str, Dict[str, Any]] = {}
        self.samples: List[Dict[str, Any]] = []
        self._init_sites_and_samples()

    def _resolve_label_tag(self) -> str:
        clean = self.s2_qc_filter == "clean_only"
        if self.split == "train":
            return "train_clean" if clean else "train"
        if self.split == "val":
            return "val_static_clean" if clean else "val_static"
        if self.split == "test_double":
            return "test_double_clean" if clean else "test_double"
        if self.split == "test_spatial":
            return "test_static_clean" if clean else "test_static"
        return "loso_all_clean" if clean else "loso_all"

    def _resolve_patch_key(self) -> str:
        if self.split == "train":
            return "train"
        if self.split == "val":
            return "val"
        if self.split in ("test_double", "test_spatial"):
            return "test"
        if self.split == "loso_train":
            return "loso_train"
        return "loso_test"

    def _init_sites_and_samples(self) -> None:
        tide_mode = "offshore" if self.use_offshore_tide else "effective"
        label_tag = self._resolve_label_tag()
        patch_key = self._resolve_patch_key()
        rng = np.random.default_rng(self.seed)

        for sname in self.site_names:
            sdir = self.processed_dir / sname
            zpath = sdir / f"{sname}.zarr"
            sp_path = sdir / "splits_and_coverage.json"
            if not zpath.exists() or not sp_path.exists():
                raise FileNotFoundError(f"Processed site artifacts missing under {sdir}")

            sp_info = json.loads(sp_path.read_text(encoding="utf-8"))
            zroot = zarr.open_group(str(zpath), mode="r")

            g_s1 = zroot["s1"]
            s1_split_id = np.asarray(g_s1["split_id"][:], dtype=np.int8)
            if self.split == "train":
                s1_indices = [int(i) for i in np.nonzero(s1_split_id == 0)[0].tolist()]
            elif self.split == "val":
                s1_indices = [int(i) for i in np.nonzero(s1_split_id == 1)[0].tolist()]
            elif self.split == "test_double":
                s1_indices = [int(i) for i in np.nonzero(s1_split_id == 2)[0].tolist()]
            else:
                s1_indices = list(range(int(s1_split_id.shape[0])))

            if self.allowed_s1_indices_by_site is not None and sname in self.allowed_s1_indices_by_site:
                allowed_s1 = self.allowed_s1_indices_by_site[sname]
                s1_indices = [idx for idx in s1_indices if idx in allowed_s1]

            h_cohort_arr = np.asarray(
                g_s1["h_offshore_m" if self.use_offshore_tide else "h_eff_m"][:],
                dtype=np.float32,
            )
            dh_cohort_arr = np.asarray(
                g_s1["dh_dt_offshore_mh" if self.use_offshore_tide else "dh_dt_mh"][:],
                dtype=np.float32,
            )
            use_effective_raw_tide = (not self.use_offshore_tide) or (
                self.split == "loso_test" and self.allow_loso_lag_sensitivity
            )
            if use_effective_raw_tide and self.use_offshore_tide:
                h_arr = np.asarray(g_s1["h_eff_m"][:], dtype=np.float32)
                dh_arr = np.asarray(g_s1["dh_dt_mh"][:], dtype=np.float32)
            else:
                h_arr = h_cohort_arr
                dh_arr = dh_cohort_arr
            mjd_arr = np.asarray(g_s1["mjd"][:], dtype=np.float64)
            scene_ids = list(g_s1.attrs["scene_ids"])
            utc_isos = list(g_s1.attrs["utc_isos"])
            s1_sentinel = int(g_s1.attrs.get("nodata_int16", S1_NODATA_INT16))
            s1_scale = float(g_s1.attrs.get("scale", 0.01))

            cohort_ref_eval_s2_idx: int = -1
            if "s2_ref_eval_idx" in zroot.attrs:
                cohort_ref_eval_s2_idx = int(zroot.attrs["s2_ref_eval_idx"])
            elif isinstance(sp_info.get("s2_ref_eval"), dict) and "zarr_idx" in sp_info["s2_ref_eval"]:
                cohort_ref_eval_s2_idx = int(sp_info["s2_ref_eval"]["zarr_idx"])

            s2_ref_cohort_h_m: Optional[float] = None
            if cohort_ref_eval_s2_idx >= 0 and "s2" in zroot:
                g_s2_cohort = zroot["s2"]
                s2_h_key = "h_offshore_m" if self.use_offshore_tide else "h_eff_m"
                if s2_h_key in g_s2_cohort:
                    s2_h_cohort_all = np.asarray(g_s2_cohort[s2_h_key][:], dtype=np.float32)
                    if 0 <= cohort_ref_eval_s2_idx < int(s2_h_cohort_all.shape[0]):
                        cand_ref_h = float(s2_h_cohort_all[cohort_ref_eval_s2_idx])
                        if np.isfinite(cand_ref_h):
                            s2_ref_cohort_h_m = cand_ref_h

            ref_eval_s2_idx: int = cohort_ref_eval_s2_idx
            s2_ref_pool: List[int] = []
            active_s2_ref_indices: List[int] = []
            s2_mjd_arr: Optional[np.ndarray] = None
            s2_h_arr: Optional[np.ndarray] = None
            s2_dh_arr: Optional[np.ndarray] = None
            s2_scene_ids: List[str] = []
            s2_refl_sentinel: int = S2_REFL_NODATA_INT16
            s2_refl_scale: float = 1e-4
            s2_ref_missing_c6_meta: bool = False

            if self.include_s2_ref:
                g_s2 = zroot["s2"]
                if "refl_int16" not in g_s2:
                    raise ValueError(
                        f"Site {sname!r} Zarr store lacks `s2/refl_int16`; rebuild with "
                        "configs/dataset.yaml."
                    )
                if ref_eval_s2_idx < 0:
                    raise ValueError(
                        f"Site {sname!r} lacks reserved `s2_ref_eval_idx`; rebuild with "
                        "`reserve_s2_ref_eval=True`."
                    )

                s2_split_id = np.asarray(g_s2["split_id"][:], dtype=np.int8)
                s2_mjd_arr = np.asarray(g_s2["mjd"][:], dtype=np.float64)
                s2_h_off_arr = np.asarray(g_s2["h_offshore_m"][:], dtype=np.float32)
                s2_dh_off_arr = np.asarray(g_s2["dh_dt_offshore_mh"][:], dtype=np.float32)
                s2_h_arr = np.asarray(
                    g_s2["h_eff_m" if use_effective_raw_tide else "h_offshore_m"][:],
                    dtype=np.float32,
                )
                s2_dh_arr = np.asarray(
                    g_s2["dh_dt_mh" if use_effective_raw_tide else "dh_dt_offshore_mh"][:],
                    dtype=np.float32,
                )
                s2_scene_ids = list(g_s2.attrs["scene_ids"])
                s2_refl_sentinel = int(g_s2.attrs.get("refl_nodata_int16", S2_REFL_NODATA_INT16))
                s2_refl_scale = float(g_s2.attrs.get("refl_scale", 1e-4))
                n_s2_site = int(s2_split_id.shape[0])
                if not (0 <= ref_eval_s2_idx < n_s2_site):
                    raise ValueError(
                        f"Invalid s2_ref_eval_idx={ref_eval_s2_idx} for site={sname!r} (n_s2={n_s2_site})."
                    )

                if self.split in ("train", "loso_train") and self.s2_ref_train_policy == "train_pool":
                    s2_tiers_tr = list(
                        g_s2.attrs.get("qc_tiers_train_space")
                        or sp_info["temporal_split"]["s2_qc_tiers_train_space"]
                    )
                    raw_c6_tr = g_s2.attrs.get("clear6_frac_train_space")
                    if raw_c6_tr is None:
                        raw_c6_tr = sp_info["temporal_split"].get("s2_clear6_frac_train_space")
                    if raw_c6_tr is None:
                        qc_path = sdir / "qc_manifest.json"
                        if qc_path.exists():
                            qc_info = json.loads(qc_path.read_text(encoding="utf-8"))
                            qc_scenes = qc_info.get("s2_scenes") or []
                            if len(qc_scenes) == n_s2_site and all(
                                ("clear6_frac_train_space" in sc and sc["clear6_frac_train_space"] is not None)
                                for sc in qc_scenes
                            ):
                                raw_c6_tr = [float(sc["clear6_frac_train_space"]) for sc in qc_scenes]

                    if raw_c6_tr is None or len(raw_c6_tr) != n_s2_site:
                        s2_ref_missing_c6_meta = True
                        warnings.warn(
                            f"Site {sname!r} lacks valid `clear6_frac_train_space` metadata; "
                            "skipping unverified train_pool S2 candidates instead of fabricating 1.0.",
                            UserWarning,
                            stacklevel=2,
                        )
                        s2_c6_tr = [float("nan")] * n_s2_site
                    else:
                        s2_c6_tr = [
                            float(v) if (v is not None and np.isfinite(float(v))) else float("nan")
                            for v in raw_c6_tr
                        ]
                    allowed_s2_tiers = {"clean", "warn"} if self.s2_qc_filter == "usable" else {"clean"}
                    tr_h_finite = s2_h_off_arr[(s2_split_id == 0) & np.isfinite(s2_h_off_arr)]
                    med_tr_h = float(np.median(tr_h_finite)) if tr_h_finite.size > 0 else float("inf")
                    s2_ref_pool = [
                        int(j)
                        for j in range(n_s2_site)
                        if int(s2_split_id[j]) == 0
                        and str(s2_tiers_tr[j]) in allowed_s2_tiers
                        and np.isfinite(float(s2_c6_tr[j]))
                        and float(s2_c6_tr[j]) >= 0.85 - 1e-12
                        and np.isfinite(float(s2_h_off_arr[j]))
                        and np.isfinite(float(s2_dh_off_arr[j]))
                        and float(s2_dh_off_arr[j]) >= -0.15 - 1e-12
                        and (j == ref_eval_s2_idx or float(s2_h_off_arr[j]) <= med_tr_h + 1e-7)
                    ]
                    active_s2_ref_indices = sorted(set(s2_ref_pool) | {ref_eval_s2_idx})
                else:
                    s2_ref_pool = [ref_eval_s2_idx]
                    active_s2_ref_indices = [ref_eval_s2_idx]

            donor_table = sp_info["donor_matching"][tide_mode][self.s2_qc_filter][self.split]
            donor_by_s1_idx: Dict[int, Dict[str, Any]] = {
                int(m["s1_zarr_idx"]): m for m in donor_table["matches"]
            }
            donor_reuse_counts: Dict[str, int] = {
                str(k): int(v) for k, v in (donor_table.get("donor_reuse_counts") or {}).items()
            }

            finite_s1_idx = sorted(
                [idx for idx in s1_indices if np.isfinite(float(h_cohort_arr[idx]))],
                key=lambda idx: (float(h_cohort_arr[idx]), idx),
            )
            if len(finite_s1_idx) >= 3:
                tide_buckets = [
                    [int(x) for x in arr.tolist()]
                    for arr in np.array_split(np.asarray(finite_s1_idx, dtype=np.int64), 3)
                    if arr.size > 0
                ]
            elif len(finite_s1_idx) > 0:
                tide_buckets = [finite_s1_idx]
            elif s1_indices:
                tide_buckets = [list(s1_indices)]
            else:
                tide_buckets = []

            s1_ipw_factor: Dict[int, float] = {int(idx): 1.0 for idx in s1_indices}
            if (
                self.mode == "temporal_stack"
                and self.train_stack_sampling == "tide_stratified"
                and len(s1_indices) > self.temporal_stack_len
                and tide_buckets
            ):
                n_total = len(s1_indices)
                k_len = self.temporal_stack_len
                p_unif = float(k_len) / float(n_total)
                n_b = len(tide_buckets)
                base_q, rem = divmod(k_len, n_b)
                combos = list(itertools.combinations(range(n_b), rem))
                p_inc: Dict[int, float] = {int(idx): 0.0 for idx in s1_indices}
                n_combos = float(len(combos))
                for extra_set in combos:
                    extra_s = set(extra_set)
                    takes = [
                        min(base_q + (1 if bi in extra_s else 0), len(b))
                        for bi, b in enumerate(tide_buckets)
                    ]
                    sum_take = sum(takes)
                    shortfall = max(k_len - sum_take, 0)
                    rem_total = max(n_total - sum_take, 0)
                    rem_prob = (
                        float(shortfall) / float(rem_total)
                        if (shortfall > 0 and rem_total > 0)
                        else 0.0
                    )
                    in_any_bucket: set = set()
                    for bi, b in enumerate(tide_buckets):
                        p1 = float(takes[bi]) / float(len(b))
                        p_tot = p1 + (1.0 - p1) * rem_prob
                        for idx in b:
                            p_inc[int(idx)] += p_tot / n_combos
                            in_any_bucket.add(int(idx))
                    for idx in s1_indices:
                        if int(idx) not in in_any_bucket:
                            p_inc[int(idx)] += rem_prob / n_combos
                s1_ipw_factor = {
                    int(idx): float(p_unif / max(p_inc[int(idx)], 1e-12))
                    for idx in s1_indices
                }

            patch_size = int(sp_info["spatial_split"]["patch_size"])
            patches = [(int(y), int(x)) for y, x in sp_info["spatial_split"]["patches"][patch_key]]
            astro_ref = g_s1.attrs.get("astro_tide_ref") or sp_info.get("astro_tide_ref")
            if (
                isinstance(astro_ref, dict)
                and astro_ref.get("n_valid", 0) > 0
                and np.isfinite(float(astro_ref.get("p05", np.nan)))
                and np.isfinite(float(astro_ref.get("p95", np.nan)))
                and float(astro_ref["p95"]) > float(astro_ref["p05"]) + 1e-6
            ):
                astro_p05 = float(astro_ref["p05"])
                astro_p95 = float(astro_ref["p95"])
            else:
                astro_p05 = float(self.tide_stats["p05"])
                astro_p95 = float(self.tide_stats["p95"])

            cached_arrays: Optional[Dict[str, Any]] = None
            if self._array_cache is not None and self.allowed_s1_indices_by_site is None:
                cache_key: SiteCacheKey = (
                    _canonical_site_key(self.processed_dir, sname),
                    self.split,
                    self.s2_qc_filter,
                    tide_mode,
                    label_tag,
                    self.include_static_canopy_prior,
                    self.include_s2_ref,
                )

                def _load_site_arrays() -> Dict[str, Any]:
                    z_s1_raw_g = zroot["s1"]["raw_int16"]
                    z_s2_water_g = zroot["s2"]["s2_water_mask"]
                    g_lbl_c = zroot["labels"][label_tag]
                    g_static_c = zroot["static"]

                    s1_raw_by_idx: Dict[int, np.ndarray] = {}
                    for idx in s1_indices:
                        s1_raw_by_idx[int(idx)] = _freeze_array(
                            np.asarray(z_s1_raw_g[int(idx)], dtype=np.int16)
                        )

                    matched_s2_indices = sorted(
                        {
                            int(drec["donor_s2_zarr_idx"])
                            for drec in donor_by_s1_idx.values()
                            if drec.get("matched") and int(drec.get("donor_s2_zarr_idx", -1)) >= 0
                        }
                    )
                    s2_water_by_idx: Dict[int, np.ndarray] = {}
                    for s2_idx in matched_s2_indices:
                        s2_water_by_idx[int(s2_idx)] = _freeze_array(
                            np.asarray(z_s2_water_g[int(s2_idx)], dtype=np.uint8)
                        )

                    s2_refl_by_idx: Dict[int, np.ndarray] = {}
                    if self.include_s2_ref and active_s2_ref_indices:
                        z_s2_refl_g = zroot["s2"]["refl_int16"]
                        for s2_idx in active_s2_ref_indices:
                            s2_refl_by_idx[int(s2_idx)] = _freeze_array(
                                np.asarray(z_s2_refl_g[int(s2_idx)], dtype=np.int16)
                            )

                    entry: Dict[str, Any] = {
                        "s1_raw_by_idx": s1_raw_by_idx,
                        "s2_water_by_idx": s2_water_by_idx,
                        "s2_refl_by_idx": s2_refl_by_idx,
                        "zone": _freeze_array(np.asarray(g_lbl_c["zone"][:])),
                        "zone_valid": _freeze_array(np.asarray(g_lbl_c["zone_valid"][:], dtype=bool)),
                        "hydro_obs": _freeze_array(np.asarray(g_lbl_c["hydro_obs"][:], dtype=np.float32)),
                        "hydro_obs_valid": _freeze_array(
                            np.asarray(g_lbl_c["hydro_obs_valid"][:], dtype=bool)
                        ),
                        "hydro_n_clear": _freeze_array(np.asarray(g_lbl_c["hydro_n_clear"][:])),
                        "dist_to_water_m": _freeze_array(
                            np.asarray(g_static_c["dist_to_water_m"][:], dtype=np.float32)
                        ),
                        "coastal_conn": _freeze_array(
                            np.asarray(g_static_c["coastal_conn"][:], dtype=bool)
                        ),
                        "static_canopy_prior": (
                            _freeze_array(
                                np.asarray(g_static_c["static_canopy_prior"][:], dtype=np.float32)
                            )
                            if self.include_static_canopy_prior
                            else None
                        ),
                    }
                    return entry

                cached_arrays = self._array_cache.get_or_load(cache_key, _load_site_arrays)
                if self.include_s2_ref and active_s2_ref_indices:
                    s2_refl_map = cached_arrays.setdefault("s2_refl_by_idx", {})
                    missing_refs = [idx for idx in active_s2_ref_indices if int(idx) not in s2_refl_map]
                    if missing_refs:
                        z_s2_refl_g = zroot["s2"]["refl_int16"]
                        for s2_idx in missing_refs:
                            s2_refl_map[int(s2_idx)] = _freeze_array(
                                np.asarray(z_s2_refl_g[int(s2_idx)], dtype=np.int16)
                            )

            self._site_handles[sname] = {
                "zroot": zroot,
                "cached_arrays": cached_arrays,
                "label_tag": label_tag,
                "patch_size": patch_size,
                "s1_indices": list(s1_indices),
                "tide_buckets": tide_buckets,
                "s1_ipw_factor": s1_ipw_factor,
                "h_arr": h_arr,
                "dh_arr": dh_arr,
                "h_cohort_arr": h_cohort_arr,
                "dh_cohort_arr": dh_cohort_arr,
                "s2_ref_cohort_h_m": s2_ref_cohort_h_m,
                "s2_ref_missing_c6_meta": s2_ref_missing_c6_meta,
                "mjd_arr": mjd_arr,
                "scene_ids": scene_ids,
                "utc_isos": utc_isos,
                "s1_sentinel": s1_sentinel,
                "s1_scale": s1_scale,
                "donor_by_s1_idx": donor_by_s1_idx,
                "donor_reuse_counts": donor_reuse_counts,
                "donor_summary": {
                    "n_s1": int(donor_table.get("n_s1", len(s1_indices))),
                    "n_matched": int(donor_table.get("n_matched", 0)),
                    "n_unique_donors": int(donor_table.get("n_unique_donors", len(donor_reuse_counts))),
                    "proxy_evaluable": bool(donor_table.get("proxy_evaluable", False)),
                    "donor_reuse_counts": donor_reuse_counts,
                    "rejection_breakdown": {
                        str(rk): int(rv)
                        for rk, rv in (donor_table.get("rejection_breakdown") or {}).items()
                    },
                },
                "proxy_evaluable": bool(donor_table["proxy_evaluable"]),
                "astro_p05": astro_p05,
                "astro_p95": astro_p95,
                "ref_eval_s2_idx": ref_eval_s2_idx,
                "s2_ref_pool": list(s2_ref_pool),
                "active_s2_ref_indices": list(active_s2_ref_indices),
                "s2_mjd_arr": s2_mjd_arr,
                "s2_h_arr": s2_h_arr,
                "s2_dh_arr": s2_dh_arr,
                "s2_scene_ids": s2_scene_ids,
                "s2_refl_sentinel": s2_refl_sentinel,
                "s2_refl_scale": s2_refl_scale,
            }

            if self.mode == "single_frame":
                for patch_yx in patches:
                    for t_idx in s1_indices:
                        self.samples.append({
                            "site": sname,
                            "patch_yx": patch_yx,
                            "frame_indices": [t_idx],
                        })
            elif self.mode == "mono_pair":
                valid_pairs: List[Tuple[int, int]] = []
                for a in s1_indices:
                    ha = float(h_cohort_arr[a])
                    if not np.isfinite(ha):
                        continue
                    for b in s1_indices:
                        if a == b:
                            continue
                        hb = float(h_cohort_arr[b])
                        if not np.isfinite(hb):
                            continue
                        if hb - ha >= self.mono_min_delta_h_m - 1e-7:
                            valid_pairs.append((a, b))
                valid_pairs.sort()
                for patch_yx in patches:
                    chosen_pairs = valid_pairs
                    if (
                        self.max_mono_pairs_per_patch is not None
                        and len(valid_pairs) > int(self.max_mono_pairs_per_patch)
                    ):
                        pick = np.sort(
                            rng.choice(len(valid_pairs), size=int(self.max_mono_pairs_per_patch), replace=False)
                        )
                        chosen_pairs = [valid_pairs[int(k)] for k in pick.tolist()]
                    for t_low, t_high in chosen_pairs:
                        self.samples.append({
                            "site": sname,
                            "patch_yx": patch_yx,
                            "frame_indices": [t_low, t_high],
                        })
            else:
                s1_sorted = sorted(s1_indices, key=lambda idx: (float(mjd_arr[idx]), idx))
                k_len = self.temporal_stack_len
                if len(s1_sorted) >= k_len:
                    pos = np.round(np.linspace(0, len(s1_sorted) - 1, k_len)).astype(int)
                    selected = [s1_sorted[int(p)] for p in pos.tolist()]
                else:
                    selected = list(s1_sorted) + [-1] * (k_len - len(s1_sorted))
                for patch_yx in patches:
                    self.samples.append({
                        "site": sname,
                        "patch_yx": patch_yx,
                        "frame_indices": selected,
                    })

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def get_site_sample_weights(self) -> List[float]:
        if not self.samples:
            return []
        counts: Dict[str, int] = {}
        for spec in self.samples:
            s = spec["site"]
            counts[s] = counts.get(s, 0) + 1
        n_sites = float(len(counts))
        return [1.0 / (n_sites * float(counts[spec["site"]])) for spec in self.samples]

    def get_astro_ref_by_site(self) -> Dict[str, Dict[str, float]]:
        return {
            sname: {
                "p05": float(hnd["astro_p05"]),
                "p95": float(hnd["astro_p95"]),
                "h_mid": 0.5 * (float(hnd["astro_p05"]) + float(hnd["astro_p95"])),
            }
            for sname, hnd in self._site_handles.items()
        }

    def get_train_tide_support_by_site(self) -> Dict[str, List[Tuple[float, float]]]:
        support: Dict[str, List[Tuple[float, float]]] = {}
        for sname, hnd in self._site_handles.items():
            h_arr = hnd["h_arr"]
            dh_arr = hnd["dh_arr"]
            pts: List[Tuple[float, float]] = []
            for idx in hnd["s1_indices"]:
                hv = float(h_arr[int(idx)])
                dhv = float(dh_arr[int(idx)])
                if np.isfinite(hv) and np.isfinite(dhv):
                    pts.append((hv, dhv))
            support[sname] = pts
        return support

    def get_donor_summary(self) -> Dict[str, Any]:
        per_site: Dict[str, Any] = {}
        total_matched = 0
        total_s1 = 0
        unique_donors: set = set()
        agg_rej: Dict[str, int] = {}
        evaluable_sites: List[str] = []
        weak_proxy_sites: List[str] = []
        for sname, hnd in self._site_handles.items():
            ds = hnd["donor_summary"]
            per_site[sname] = dict(ds)
            total_s1 += int(ds["n_s1"])
            total_matched += int(ds["n_matched"])
            for did in ds["donor_reuse_counts"]:
                unique_donors.add(f"{sname}:{did}")
            for rk, rv in (ds.get("rejection_breakdown") or {}).items():
                agg_rej[str(rk)] = agg_rej.get(str(rk), 0) + int(rv)
            if bool(ds["proxy_evaluable"]):
                evaluable_sites.append(sname)
            else:
                weak_proxy_sites.append(sname)
        any_eval = len(evaluable_sites) > 0
        all_eval = bool(per_site) and len(weak_proxy_sites) == 0
        return {
            "n_s1": int(total_s1),
            "n_matched": int(total_matched),
            "n_unique_donors": int(len(unique_donors)),
            "proxy_evaluable": bool(any_eval and total_matched >= 2 and len(unique_donors) >= 2),
            "all_sites_proxy_evaluable": bool(all_eval),
            "evaluable_sites": evaluable_sites,
            "weak_proxy_sites": weak_proxy_sites,
            "rejection_breakdown": agg_rej,
            "per_site": per_site,
        }

    def _sample_tide_stratified_frames(self, hnd: Dict[str, Any], index: int) -> List[int]:
        s1_indices: List[int] = hnd["s1_indices"]
        mjd_arr = hnd["mjd_arr"]
        k_len = self.temporal_stack_len

        if len(s1_indices) <= k_len:
            s1_sorted = sorted(s1_indices, key=lambda idx: (float(mjd_arr[idx]), idx))
            return s1_sorted + [-1] * (k_len - len(s1_sorted))

        rng = np.random.default_rng([self.seed, self._epoch, int(index)])
        buckets = [b for b in hnd["tide_buckets"] if len(b) > 0]
        chosen: List[int] = []
        if buckets:
            n_b = len(buckets)
            base_q, rem = divmod(k_len, n_b)
            quotas = [base_q] * n_b
            if rem > 0:
                extra_buckets = rng.permutation(n_b)[:rem].tolist()
                for bi in extra_buckets:
                    quotas[int(bi)] += 1
            for bucket, q in zip(buckets, quotas):
                take = min(int(q), len(bucket))
                if take > 0:
                    picks = rng.choice(bucket, size=take, replace=False).tolist()
                    chosen.extend(int(x) for x in picks)

        if len(chosen) < k_len:
            used = set(chosen)
            remaining = [idx for idx in s1_indices if idx not in used]
            need = min(k_len - len(chosen), len(remaining))
            if need > 0:
                extra = rng.choice(remaining, size=need, replace=False).tolist()
                chosen.extend(int(x) for x in extra)

        chosen.sort(key=lambda idx: (float(mjd_arr[idx]), idx))
        return chosen

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        spec = self.samples[index]
        sname = spec["site"]
        y0, x0 = spec["patch_yx"]

        hnd = self._site_handles[sname]
        if self.mode == "temporal_stack" and self.train_stack_sampling == "tide_stratified":
            frame_indices: List[int] = self._sample_tide_stratified_frames(hnd, index)
        else:
            frame_indices = spec["frame_indices"]

        zroot = hnd["zroot"]
        cached = hnd.get("cached_arrays")
        ps = hnd["patch_size"]
        y1, x1 = y0 + ps, x0 + ps
        t_len = len(frame_indices)

        s1_out = np.zeros((t_len, 2, ps, ps), dtype=np.float32)
        s1_raw_db_out = np.zeros((t_len, 2, ps, ps), dtype=np.float32) if self.include_raw_s1_db else None
        s1_valid_out = np.zeros((t_len, ps, ps), dtype=bool)
        h_raw = np.full((t_len,), np.nan, dtype=np.float32)
        dh_raw = np.full((t_len,), np.nan, dtype=np.float32)
        h_cohort_raw = np.full((t_len,), np.nan, dtype=np.float32)
        dh_cohort_raw = np.full((t_len,), np.nan, dtype=np.float32)
        frame_valid = np.zeros((t_len,), dtype=bool)

        inund_target = np.zeros((t_len, ps, ps), dtype=np.float32)
        inund_valid = np.zeros((t_len, ps, ps), dtype=bool)
        inund_weight = np.zeros((t_len,), dtype=np.float32)
        inund_donor_inv_freq = np.zeros((t_len,), dtype=np.float32)

        meta_scene_ids: List[str] = []
        meta_utc_isos: List[str] = []
        meta_donor_ids: List[Optional[str]] = []
        meta_delta_h: List[Optional[float]] = []
        meta_delta_t: List[Optional[float]] = []
        meta_donor_tiers: List[Optional[str]] = []

        if cached is None:
            z_s1_raw = zroot["s1"]["raw_int16"]
            z_s2_water = zroot["s2"]["s2_water_mask"]
        else:
            z_s1_raw = None
            z_s2_water = None

        for fi, t_idx in enumerate(frame_indices):
            if t_idx < 0:
                meta_scene_ids.append("")
                meta_utc_isos.append("")
                meta_donor_ids.append(None)
                meta_delta_h.append(None)
                meta_delta_t.append(None)
                meta_donor_tiers.append(None)
                continue

            frame_valid[fi] = True
            if cached is not None:
                raw_patch = np.array(
                    cached["s1_raw_by_idx"][int(t_idx)][:, y0:y1, x0:x1],
                    dtype=np.int16,
                    copy=True,
                )
            else:
                raw_patch = np.asarray(z_s1_raw[t_idx, :, y0:y1, x0:x1], dtype=np.int16)
            db, valid_px = decode_s1_db_and_valid(
                raw_patch,
                sentinel=hnd["s1_sentinel"],
                scale=hnd["s1_scale"],
                reduce_channel_axis=0,
            )
            s1_valid_out[fi] = valid_px
            for c in range(2):
                if s1_raw_db_out is not None:
                    s1_raw_db_out[fi, c] = np.where(valid_px, db[c], np.float32(0.0))
                norm_c = (db[c] - self.s1_mean[c]) / self.s1_std[c]
                norm_c = np.clip(norm_c, -self.norm_clip, self.norm_clip)
                s1_out[fi, c] = np.where(valid_px, norm_c, np.float32(0.0))

            h_raw[fi] = hnd["h_arr"][t_idx]
            dh_raw[fi] = hnd["dh_arr"][t_idx]
            h_cohort_raw[fi] = hnd["h_cohort_arr"][t_idx]
            dh_cohort_raw[fi] = hnd["dh_cohort_arr"][t_idx]

            meta_scene_ids.append(hnd["scene_ids"][t_idx])
            meta_utc_isos.append(hnd["utc_isos"][t_idx])

            drec = hnd["donor_by_s1_idx"].get(t_idx)
            if drec is not None and drec["matched"] and int(drec["donor_s2_zarr_idx"]) >= 0:
                s2_idx = int(drec["donor_s2_zarr_idx"])
                if cached is not None:
                    wm = np.array(
                        cached["s2_water_by_idx"][s2_idx][y0:y1, x0:x1],
                        dtype=np.uint8,
                        copy=True,
                    )
                else:
                    wm = np.asarray(z_s2_water[s2_idx, y0:y1, x0:x1], dtype=np.uint8)
                valid_w = (wm != IGNORE_INDEX) & valid_px
                inund_valid[fi] = valid_w
                inund_target[fi] = np.where(valid_w & (wm == 1), np.float32(1.0), np.float32(0.0))
                inund_weight[fi] = np.float32(drec["weight"])
                donor_id = drec.get("donor_scene_id")
                reuse_cnt = hnd["donor_reuse_counts"].get(str(donor_id), 1) if donor_id is not None else 1
                ipw_factor = float(hnd["s1_ipw_factor"].get(int(t_idx), 1.0))
                inund_donor_inv_freq[fi] = np.float32(ipw_factor / max(int(reuse_cnt), 1))
                meta_donor_ids.append(donor_id)
                meta_delta_h.append(drec["delta_h_m"])
                meta_delta_t.append(drec["delta_t_days"])
                meta_donor_tiers.append(drec["donor_qc_tier"])
            else:
                meta_donor_ids.append(None)
                meta_delta_h.append(None)
                meta_delta_t.append(None)
                meta_donor_tiers.append(None)

        tide_state, tide_valid = encode_tide_state(
            h_raw,
            dh_raw,
            h_mean=self.tide_stats["h_mean"],
            h_std=self.tide_stats["h_std"],
            dh_dt_std=self.tide_stats["dh_dt_std"],
            p05=hnd["astro_p05"],
            p95=hnd["astro_p95"],
        )
        tide_valid = tide_valid & frame_valid
        tide_state = np.where(tide_valid[:, None], tide_state, np.float32(0.0))
        h_eff_clean = np.where(tide_valid, h_raw, np.float32(0.0)).astype(np.float32)
        dh_dt_clean = np.where(tide_valid, dh_raw, np.float32(0.0)).astype(np.float32)

        if cached is not None:
            zone_target = np.array(cached["zone"][y0:y1, x0:x1], dtype=np.int64, copy=True)
            zone_valid = np.array(cached["zone_valid"][y0:y1, x0:x1], dtype=bool, copy=True)
            hydro_obs_target = np.array(cached["hydro_obs"][y0:y1, x0:x1], dtype=np.float32, copy=True)
            hydro_obs_valid = np.array(cached["hydro_obs_valid"][y0:y1, x0:x1], dtype=bool, copy=True)
            hydro_n_clear = np.array(cached["hydro_n_clear"][y0:y1, x0:x1], dtype=np.int32, copy=True)
            dist_to_water_m = np.array(cached["dist_to_water_m"][y0:y1, x0:x1], dtype=np.float32, copy=True)
            coastal_conn = np.array(cached["coastal_conn"][y0:y1, x0:x1], dtype=bool, copy=True)
        else:
            g_lbl = zroot["labels"][hnd["label_tag"]]
            zone_target = np.array(g_lbl["zone"][y0:y1, x0:x1], dtype=np.int64, copy=True)
            zone_valid = np.array(g_lbl["zone_valid"][y0:y1, x0:x1], dtype=bool, copy=True)
            hydro_obs_target = np.array(g_lbl["hydro_obs"][y0:y1, x0:x1], dtype=np.float32, copy=True)
            hydro_obs_valid = np.array(g_lbl["hydro_obs_valid"][y0:y1, x0:x1], dtype=bool, copy=True)
            hydro_n_clear = np.array(g_lbl["hydro_n_clear"][y0:y1, x0:x1], dtype=np.int32, copy=True)

            g_static = zroot["static"]
            dist_to_water_m = np.array(g_static["dist_to_water_m"][y0:y1, x0:x1], dtype=np.float32, copy=True)
            coastal_conn = np.array(g_static["coastal_conn"][y0:y1, x0:x1], dtype=bool, copy=True)

        cohort_tide_valid = frame_valid & np.isfinite(h_cohort_raw) & np.isfinite(dh_cohort_raw)
        meta_cohort_h_m: List[Optional[float]] = [
            float(h_cohort_raw[fi]) if bool(frame_valid[fi] and np.isfinite(h_cohort_raw[fi])) else None
            for fi in range(t_len)
        ]

        if self.mode == "mono_pair" and t_len == 2:
            mono_valid = bool(
                cohort_tide_valid[0]
                and cohort_tide_valid[1]
                and (float(h_cohort_raw[1] - h_cohort_raw[0]) >= self.mono_min_delta_h_m - 1e-6)
            )
            mono_same_phase = bool(
                mono_valid
                and is_same_phase_or_both_slack(
                    float(dh_cohort_raw[0]), float(dh_cohort_raw[1]), slack_dh_dt_mh=self.slack_dh_dt_mh
                )
            )
        else:
            mono_valid = False
            mono_same_phase = False

        sample: Dict[str, Any] = {
            "s1": torch.from_numpy(s1_out),
            "s1_valid": torch.from_numpy(s1_valid_out),
            "tide_state": torch.from_numpy(tide_state),
            "h_eff_m": torch.from_numpy(h_eff_clean),
            "dh_dt_mh": torch.from_numpy(dh_dt_clean),
            "tide_valid": torch.from_numpy(tide_valid),
            "frame_valid": torch.from_numpy(frame_valid),
            "inund_target": torch.from_numpy(inund_target),
            "inund_valid": torch.from_numpy(inund_valid),
            "inund_weight": torch.from_numpy(inund_weight),
            "inund_donor_inv_freq": torch.from_numpy(inund_donor_inv_freq),
            "hydro_obs_target": torch.from_numpy(hydro_obs_target),
            "hydro_obs_valid": torch.from_numpy(hydro_obs_valid),
            "hydro_n_clear": torch.from_numpy(hydro_n_clear),
            "zone_target": torch.from_numpy(zone_target),
            "zone_valid": torch.from_numpy(zone_valid),
            "dist_to_water_m": torch.from_numpy(dist_to_water_m),
            "coastal_conn": torch.from_numpy(coastal_conn),
            "astro_p05_m": torch.tensor(float(hnd["astro_p05"]), dtype=torch.float32),
            "astro_p95_m": torch.tensor(float(hnd["astro_p95"]), dtype=torch.float32),
            "mono_pair_valid": torch.tensor(mono_valid, dtype=torch.bool),
            "mono_same_phase": torch.tensor(mono_same_phase, dtype=torch.bool),
            "meta": {
                "site": sname,
                "split": self.split,
                "patch_yx": (int(y0), int(x0)),
                "scene_ids": meta_scene_ids,
                "utc_isos": meta_utc_isos,
                "donor_scene_ids": meta_donor_ids,
                "delta_h_m": meta_delta_h,
                "delta_t_days": meta_delta_t,
                "donor_qc_tiers": meta_donor_tiers,
                "cohort_h_m": meta_cohort_h_m,
                "s2_ref_cohort_h_m": hnd["s2_ref_cohort_h_m"],
            },
        }

        if s1_raw_db_out is not None:
            sample["s1_raw_db"] = torch.from_numpy(s1_raw_db_out)

        if self.include_static_canopy_prior:
            if cached is not None and cached["static_canopy_prior"] is not None:
                prior = np.array(
                    cached["static_canopy_prior"][:, y0:y1, x0:x1],
                    dtype=np.float32,
                    copy=True,
                )
            else:
                prior = np.array(
                    zroot["static"]["static_canopy_prior"][:, y0:y1, x0:x1],
                    dtype=np.float32,
                    copy=True,
                )
            sample["static_canopy_prior"] = torch.from_numpy(prior)

        if self.include_s2_ref:
            s2_payload = self._load_s2_ref_for_sample(
                hnd=hnd,
                frame_indices=frame_indices,
                y0=y0,
                y1=y1,
                x0=x0,
                x1=x1,
                index=index,
            )
            sample["s2_ref"] = s2_payload["s2_ref"]
            sample["s2_valid"] = s2_payload["s2_valid"]
            sample["s2_tide_state"] = s2_payload["s2_tide_state"]
            sample["s2_tide_valid"] = s2_payload["s2_tide_valid"]
            sample["s2_h_raw_m"] = s2_payload["s2_h_raw_m"]
            sample["s2_present"] = s2_payload["s2_present"]
            sample["meta"]["s2_ref_scene_id"] = s2_payload["meta_scene_id"]
            sample["meta"]["s2_ref_zarr_idx"] = s2_payload["meta_zarr_idx"]
            sample["meta"]["s2_ref_h_m"] = s2_payload["meta_h_m"]
            sample["meta"]["s2_ref_dh_mh"] = s2_payload["meta_dh_mh"]

        return sample

    def _load_s2_ref_for_sample(
        self,
        *,
        hnd: Dict[str, Any],
        frame_indices: Sequence[int],
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        index: int,
    ) -> Dict[str, Any]:
        ps = int(hnd["patch_size"])
        ref_eval_idx = int(hnd["ref_eval_s2_idx"])
        rng_s2 = np.random.default_rng([self.seed, self._epoch, int(index), 991])

        no_eligible_train_ref = False
        if self.split in ("train", "loso_train") and self.s2_ref_train_policy == "train_pool":
            s2_mjd_arr = hnd["s2_mjd_arr"]
            matched_donor_s2_indices: set = set()
            matched_donor_mjds: List[float] = []
            for t_idx in frame_indices:
                if int(t_idx) < 0:
                    continue
                drec = hnd["donor_by_s1_idx"].get(int(t_idx))
                if drec is not None and drec.get("matched") and int(drec.get("donor_s2_zarr_idx", -1)) >= 0:
                    d_idx = int(drec["donor_s2_zarr_idx"])
                    matched_donor_s2_indices.add(d_idx)
                    matched_donor_mjds.append(float(s2_mjd_arr[d_idx]))

            cand_pool = list(hnd["s2_ref_pool"])
            if ref_eval_idx >= 0 and ref_eval_idx not in cand_pool:
                cand_pool.append(ref_eval_idx)
            eligible_refs = [
                int(c_idx)
                for c_idx in cand_pool
                if (int(c_idx) not in matched_donor_s2_indices)
                and all(
                    np.isfinite(float(s2_mjd_arr[int(c_idx)]))
                    and np.isfinite(dm)
                    and abs(float(s2_mjd_arr[int(c_idx)]) - dm) >= 14.0 - 1e-9
                    for dm in matched_donor_mjds
                )
            ]
            if eligible_refs:
                chosen_s2_idx = int(eligible_refs[int(rng_s2.integers(0, len(eligible_refs)))])
            else:
                chosen_s2_idx = -1
                no_eligible_train_ref = True
        else:
            chosen_s2_idx = ref_eval_idx

        if no_eligible_train_ref or self.force_drop_s2:
            dropped = True
        elif self.s2_drop_prob > 0.0:
            dropped = bool(rng_s2.random() < self.s2_drop_prob)
        else:
            dropped = False

        if dropped:
            s2_ref_out = np.zeros((6, ps, ps), dtype=np.float32)
            s2_valid_mask = np.zeros((ps, ps), dtype=bool)
        else:
            cached = hnd.get("cached_arrays")
            if cached is not None and int(chosen_s2_idx) in cached.get("s2_refl_by_idx", {}):
                raw_s2 = np.array(
                    cached["s2_refl_by_idx"][int(chosen_s2_idx)][:, y0:y1, x0:x1],
                    dtype=np.int16,
                    copy=True,
                )
            else:
                raw_s2 = np.asarray(
                    hnd["zroot"]["s2"]["refl_int16"][int(chosen_s2_idx), :, y0:y1, x0:x1],
                    dtype=np.int16,
                )

            refl, valid_s2 = decode_s2_refl_and_valid(
                raw_s2,
                sentinel=hnd["s2_refl_sentinel"],
                scale=hnd["s2_refl_scale"],
                reduce_channel_axis=0,
            )
            assert self.s2_refl_mean is not None and self.s2_refl_std is not None
            s2_ref_out = np.zeros((6, ps, ps), dtype=np.float32)
            for c in range(6):
                norm_c = (refl[c] - self.s2_refl_mean[c]) / self.s2_refl_std[c]
                norm_c = np.clip(norm_c, -self.norm_clip, self.norm_clip)
                s2_ref_out[c] = np.where(valid_s2, norm_c, np.float32(0.0))
            s2_valid_mask = valid_s2.copy()

            if self.s2_jitter_prob > 0.0 and rng_s2.random() < self.s2_jitter_prob:
                gain = rng_s2.uniform(0.90, 1.10, size=(6, 1, 1)).astype(np.float32)
                offset = rng_s2.uniform(-0.08, 0.08, size=(6, 1, 1)).astype(np.float32)
                s2_ref_out = s2_ref_out * gain + offset

            if self.s2_cutout_prob > 0.0 and rng_s2.random() < self.s2_cutout_prob:
                n_rects = int(rng_s2.integers(1, 3))
                min_side = min(16, ps)
                max_side = min(48, ps)
                for _ in range(n_rects):
                    rh = int(rng_s2.integers(min_side, max_side + 1))
                    rw = int(rng_s2.integers(min_side, max_side + 1))
                    ry0 = int(rng_s2.integers(0, max(ps - rh + 1, 1)))
                    rx0 = int(rng_s2.integers(0, max(ps - rw + 1, 1)))
                    s2_valid_mask[ry0 : ry0 + rh, rx0 : rx0 + rw] = False

        finite_px = np.all(np.isfinite(s2_ref_out), axis=0)
        s2_valid_mask = s2_valid_mask & finite_px
        s2_ref_out = np.where(s2_valid_mask[None, :, :], s2_ref_out, np.float32(0.0)).astype(np.float32)
        s2_valid_out = s2_valid_mask[None, :, :].astype(np.float32)
        s2_present = bool(s2_valid_mask.any())

        if s2_present:
            s2_h_val = float(hnd["s2_h_arr"][chosen_s2_idx])
            s2_dh_val = float(hnd["s2_dh_arr"][chosen_s2_idx])
            s2_ts_arr, s2_tv_arr = encode_tide_state(
                np.array([s2_h_val], dtype=np.float32),
                np.array([s2_dh_val], dtype=np.float32),
                h_mean=self.tide_stats["h_mean"],
                h_std=self.tide_stats["h_std"],
                dh_dt_std=self.tide_stats["dh_dt_std"],
                p05=hnd["astro_p05"],
                p95=hnd["astro_p95"],
            )
            s2_tide_valid = bool(s2_tv_arr[0])
            s2_tide_state = (
                s2_ts_arr[0].astype(np.float32)
                if s2_tide_valid
                else np.zeros((5,), dtype=np.float32)
            )
            s2_h_raw_m = float(s2_h_val) if s2_tide_valid else 0.0
            meta_scene_id: Optional[str] = str(hnd["s2_scene_ids"][chosen_s2_idx])
            meta_zarr_idx: int = int(chosen_s2_idx)
            meta_h_m: Optional[float] = float(s2_h_val) if np.isfinite(s2_h_val) else None
            meta_dh_mh: Optional[float] = float(s2_dh_val) if np.isfinite(s2_dh_val) else None
        else:
            s2_tide_state = np.zeros((5,), dtype=np.float32)
            s2_tide_valid = False
            s2_h_raw_m = 0.0
            meta_scene_id = None
            meta_zarr_idx = -1
            meta_h_m = None
            meta_dh_mh = None

        return {
            "s2_ref": torch.from_numpy(s2_ref_out),
            "s2_valid": torch.from_numpy(s2_valid_out),
            "s2_tide_state": torch.from_numpy(s2_tide_state),
            "s2_tide_valid": torch.tensor(s2_tide_valid, dtype=torch.bool),
            "s2_h_raw_m": torch.tensor(s2_h_raw_m, dtype=torch.float32),
            "s2_present": torch.tensor(s2_present, dtype=torch.bool),
            "meta_scene_id": meta_scene_id,
            "meta_zarr_idx": meta_zarr_idx,
            "meta_h_m": meta_h_m,
            "meta_dh_mh": meta_dh_mh,
        }

def compute_train_zone_class_weights(
    processed_dir: Union[str, Path],
    sites: Union[str, Sequence[str]],
    *,
    s2_qc_filter: str = "usable",
    power: float = 0.5,
    min_w: float = 0.5,
    max_w: float = 5.0,
) -> torch.Tensor:
    if s2_qc_filter not in VALID_S2_QC_FILTERS:
        raise ValueError(
            f"Unsupported s2_qc_filter={s2_qc_filter!r}; expected one of {VALID_S2_QC_FILTERS}"
        )
    site_list = [sites] if isinstance(sites, str) else [str(s) for s in sites]
    if not site_list:
        raise ValueError("sites must be non-empty.")

    base = Path(processed_dir)
    label_key = "train_clean" if s2_qc_filter == "clean_only" else "train"
    counts = np.zeros((5,), dtype=np.float64)

    for sname in site_list:
        sp_path = base / sname / "splits_and_coverage.json"
        if not sp_path.exists():
            raise FileNotFoundError(f"splits_and_coverage.json not found: {sp_path}")
        sp_info = json.loads(sp_path.read_text(encoding="utf-8"))
        lbl_summaries = sp_info.get("label_summaries") or {}
        if label_key not in lbl_summaries:
            raise KeyError(f"Missing label_summaries[{label_key!r}] in {sp_path}")
        cc = lbl_summaries[label_key].get("class_counts") or {}
        for k in range(5):
            canon_key = f"C{k}_{ZONE_NAMES[k]}"
            if canon_key in cc:
                counts[k] += float(cc[canon_key])
            else:
                prefix = f"C{k}_"
                for ck, cv in cc.items():
                    if str(ck).startswith(prefix):
                        counts[k] += float(cv)
                        break

    pos = counts[counts > 0.0]
    if pos.size == 0:
        return torch.ones((5,), dtype=torch.float32)

    median_cnt = float(np.median(pos))
    raw_w = np.ones((5,), dtype=np.float64)
    for k in range(5):
        if counts[k] > 0.0:
            raw_w[k] = float(np.clip((median_cnt / counts[k]) ** float(power), float(min_w), float(max_w)))
        else:
            raw_w[k] = 1.0
    mean_w = float(np.mean(raw_w))
    norm_w = raw_w / max(mean_w, 1e-12)
    return torch.tensor(norm_w, dtype=torch.float32)

def tidal_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not batch:
        return {}
    out: Dict[str, Any] = {}
    keys = list(batch[0].keys())
    for k in keys:
        if k == "meta":
            out["meta"] = [item["meta"] for item in batch]
        else:
            out[k] = torch.stack([item[k] for item in batch], dim=0)
    return out

def create_tidal_dataloader(
    dataset: TidalInundationDataset,
    *,
    batch_size: int = 8,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    **kwargs: Any,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=bool(drop_last),
        collate_fn=tidal_collate_fn,
        **kwargs,
    )
