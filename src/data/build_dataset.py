"""Streaming Zarr dataset builder with split-local normalization and donor matching."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numcodecs
import numpy as np
import rasterio
from rasterio.windows import Window
import yaml
import zarr

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.fes_query import FES2022Query
from src.data.inspect_gee_exports import (
    S2_BANDS_REQUIRED,
    S2_REFL_BANDS,
    SITE_COASTAL_REFS,
    SITE_UPLAND_DEM_MIN_M,
    _band_name_map,
    _load_s2_catalog,
    _parse_scene_mjd,
    _read_csv_rows,
    audit_site,
)
from src.data.labels import (
    DEM_NODATA_INT16,
    IGNORE_INDEX,
    S1_NODATA_INT16,
    S2_REFL_BAND_ORDER,
    S2_REFL_INT16_MAX,
    S2_REFL_INT16_SCALE,
    S2_REFL_NODATA_INT16,
    S2_REFL_SCALE,
    SPLIT_TO_ID,
    STRIP_PATTERN_DEFAULT,
    assign_temporal_blocks_metadata_only,
    build_spatial_strip_masks,
    compute_astronomical_tide_ref,
    compute_coastal_connectivity,
    compute_five_class_labels,
    compute_s2_scene_water_and_ndvi,
    decode_s1_db_and_valid,
    decode_s2_refl_and_valid,
    encode_s2_refl_int16,
    evaluate_s2_scene_qc_on_mask,
    extract_full_roi_patches,
    extract_split_patches,
    fit_train_only_tidal_lag,
    get_intertidal_probe_candidates,
    match_s1_to_s2_donors,
    query_tide_and_rate,
    select_s2_ref_eval_scene,
    select_static_strip_axis,
    select_train_intertidal_probe_mask,
    verify_cross_split_buffer,
)

def load_dataset_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    default_cfg: Dict[str, Any] = {
        "paths": {
            "raw_dir": "data/gee_raw",
            "processed_dir": "data/processed_multisource",
            "fes_dir": "data/fes2022",
        },
        "sites": ["gaoqiao_shankou", "maipo_futian", "sundarbans_west"],
        "coastal_refs": {k: list(v) for k, v in SITE_COASTAL_REFS.items()},
        "audit": {"stride": 1, "require_pass": True},
        "coastal_conn": {
            "seed_min_px": 10000,
            "seed_min_jrc_mean": 60.0,
            "fallback_min_jrc_mean": 50.0,
            "low_dem_max_m": 8.0,
            "jrc_open_water_min": 80.0,
            "jrc_conduct_min": 5.0,
            "dem_nodata": DEM_NODATA_INT16,
            "dem_scale": 0.01,
            "pixel_size_m": 10.0,
        },
        "spatial_split": {
            "n_strips": 5,
            "strip_pattern": list(STRIP_PATTERN_DEFAULT),
            "buffer_px": 16,
            "patch_size": 128,
            "stride_train": 64,
            "stride_eval": 128,
        },
        "temporal_split": {
            "block_days": 14.0,
            "ratios": {"train": 0.60, "val": 0.20, "test": 0.20},
        },
        "tidal_lag": {
            "lag_min_h": -3.5,
            "lag_max_h": 3.5,
            "lag_step_h": 0.5,
            "min_probe_px": 1000,
            "min_s2_scenes": 4,
            "min_s1_scenes": 5,
            "dh_dt_half_window_h": 0.5,
            "min_identifiable_score": 0.25,
            "min_margin_over_zero": 0.05,
            "max_sensor_peak_diff_h": 1.5,
            "min_sensor_peak_score": 0.15,
            "astro_ref_start_utc": "2022-01-01T00:00:00Z",
            "astro_ref_hours": 17520,
        },
        "s1": {"nodata_int16": S1_NODATA_INT16, "scale": 0.01, "norm_clip": 5.0},
        "labels": {
            "ignore_index": IGNORE_INDEX,
            "min_clear_abs": 6,
            "min_clear_frac": 0.4,
            "c0_hydro_min": 0.90,
            "c1_hydro_min": 0.05,
            "c1_min_water_cnt": 2,
            "c1_ndvi_max": 0.30,
            "c2_hydro_min": 0.05,
            "c2_min_water_cnt": 2,
            "mndwi_water_min": 0.0,
            "vis_mean_max": 0.15,
            "s2_refl_scale": S2_REFL_SCALE,
        },
        "donor_matching": {
            "max_delta_h_m": 0.25,
            "max_delta_t_days": 365.0,
            "slack_dh_dt_mh": 0.08,
            "dh_scale_m": 0.15,
            "dt_scale_days": 365.0,
            "min_eval_matched": 2,
            "min_eval_unique_donors": 2,
        },
        "s2_ref": {
            "write_s2_refl": False,
            "reserve_s2_ref_eval": False,
            "min_clear6_frac": 0.90,
            "relaxed_clear6_frac": 0.80,
            "min_dh_dt_mh": -0.15,
            "refl_nodata_int16": S2_REFL_NODATA_INT16,
            "refl_int16_scale": S2_REFL_INT16_SCALE,
            "refl_int16_max": S2_REFL_INT16_MAX,
        },
        "zarr": {"chunk_hw": 128, "compressor": "zstd", "clevel": 3},
    }
    if config_path is None:
        return default_cfg
    with Path(config_path).open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    return _deep_merge(default_cfg, loaded)

def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out

def _resolve_s2_ref_flags(cfg: Dict[str, Any]) -> Tuple[bool, bool, Dict[str, Any]]:
    s2_ref_cfg = dict(cfg.get("s2_ref") or {})
    write_s2_refl = bool(
        cfg["write_s2_refl"] if "write_s2_refl" in cfg else s2_ref_cfg.get("write_s2_refl", False)
    )
    reserve_s2_ref_eval = bool(
        cfg["reserve_s2_ref_eval"]
        if "reserve_s2_ref_eval" in cfg
        else s2_ref_cfg.get("reserve_s2_ref_eval", False)
    )
    return write_s2_refl, reserve_s2_ref_eval, s2_ref_cfg

def _guard_not_legacy_processed_dir(out_dir: Path, *, is_site_dir: bool = True) -> None:
    del is_site_dir
    protected_roots = [
        (ROOT_DIR / "data" / "processed_sar").resolve(),
        (Path.cwd() / "data" / "processed_sar").resolve(),
    ]
    protected_norm = {os.path.normcase(str(p)) for p in protected_roots}
    resolved = Path(out_dir).resolve()
    for ancestor in (resolved, *resolved.parents):
        if os.path.normcase(str(ancestor)) in protected_norm:
            raise ValueError(
                f"Refusing to write multi-source multi-source (`write_s2_refl` / `reserve_s2_ref_eval`) "
                f"artifacts into protected legacy directory {resolved} (under `{ancestor}`); "
                "specify an isolated output directory such as `data/processed_multisource`."
            )

def _make_compressor(zarr_cfg: Dict[str, Any]) -> numcodecs.Blosc:
    cname = str(zarr_cfg.get("compressor", "zstd"))
    clevel = int(zarr_cfg.get("clevel", 3))
    return numcodecs.Blosc(cname=cname, clevel=clevel, shuffle=numcodecs.Blosc.BITSHUFFLE)

def _compute_tide_summary(h_arr: np.ndarray, dh_arr: np.ndarray) -> Dict[str, Any]:
    h_f = np.asarray(h_arr, dtype=np.float64)
    dh_f = np.asarray(dh_arr, dtype=np.float64)
    h_valid = h_f[np.isfinite(h_f)]
    dh_valid = dh_f[np.isfinite(dh_f)]

    if h_valid.size > 0:
        h_mean = float(np.mean(h_valid))
        h_std = float(np.std(h_valid))
        p05 = float(np.percentile(h_valid, 5))
        p95 = float(np.percentile(h_valid, 95))
    else:
        h_mean, h_std, p05, p95 = 0.0, 1.0, -1.0, 1.0

    dh_std = float(np.std(dh_valid)) if dh_valid.size > 0 else 1.0
    return {
        "mean": h_mean,
        "std": h_std,
        "dh_dt_std": dh_std,
        "p05": p05,
        "p95": p95,
        "h_samples": h_valid.astype(np.float64),
        "dh_dt_samples": dh_valid.astype(np.float64),
    }

def _compute_static_canopy_prior_chunked(
    train_s2_entries: List[Dict[str, Any]],
    s2_open: Dict[Any, Tuple[rasterio.DatasetReader, Dict[str, int]]],
    height: int,
    width: int,
    refl_scale: float = S2_REFL_SCALE,
    row_strip: int = 256,
) -> np.ndarray:
    prior = np.zeros((4, height, width), dtype=np.float32)
    n_tr = len(train_s2_entries)
    if n_tr == 0:
        return prior

    sc = np.float32(refl_scale)
    for r0 in range(0, height, int(row_strip)):
        r1 = min(r0 + int(row_strip), height)
        rh = r1 - r0
        win = Window(0, r0, width, rh)

        ndvi_stack = np.full((n_tr, rh, width), np.nan, dtype=np.float32)
        b8_stack = np.full((n_tr, rh, width), np.nan, dtype=np.float32)
        b11_stack = np.full((n_tr, rh, width), np.nan, dtype=np.float32)
        clear_cnt = np.zeros((rh, width), dtype=np.int32)

        for idx, entry in enumerate(train_s2_entries):
            ds, bmap = s2_open[entry["raster_key"]]
            pref = entry["row"]["band_prefix"].strip()
            b2 = ds.read(bmap[f"{pref}_B2"], window=win)
            b3 = ds.read(bmap[f"{pref}_B3"], window=win)
            b4 = ds.read(bmap[f"{pref}_B4"], window=win)
            b8 = ds.read(bmap[f"{pref}_B8"], window=win)
            b11 = ds.read(bmap[f"{pref}_B11"], window=win)
            b12 = ds.read(bmap[f"{pref}_B12"], window=win)
            scl = ds.read(bmap[f"{pref}_SCL"], window=win)

            clear6 = (
                np.isin(scl, [4, 5, 6, 7])
                & (b2 > 0)
                & (b3 > 0)
                & (b4 > 0)
                & (b8 > 0)
                & (b11 > 0)
                & (b12 > 0)
            )
            if clear6.any():
                b4_f = b4.astype(np.float32) * sc
                b8_f = b8.astype(np.float32) * sc
                b11_f = b11.astype(np.float32) * sc
                ndvi = (b8_f - b4_f) / (b8_f + b4_f + np.float32(1e-6))

                ndvi_stack[idx, clear6] = ndvi[clear6]
                b8_stack[idx, clear6] = b8_f[clear6]
                b11_stack[idx, clear6] = b11_f[clear6]
                clear_cnt += clear6.astype(np.int32)

        has_obs = clear_cnt > 0
        if has_obs.any():
            prior[0, r0:r1, :][has_obs] = np.nanmedian(ndvi_stack[:, has_obs], axis=0).astype(np.float32)
            prior[1, r0:r1, :][has_obs] = np.nanmedian(b8_stack[:, has_obs], axis=0).astype(np.float32)
            prior[2, r0:r1, :][has_obs] = np.nanmedian(b11_stack[:, has_obs], axis=0).astype(np.float32)
        prior[3, r0:r1, :] = (clear_cnt.astype(np.float32) / np.float32(n_tr))

    return prior

def _write_label_group(
    labels_root: zarr.Group,
    tag: str,
    res: Dict[str, Any],
    chunks_2d: Tuple[int, int],
    compressor: numcodecs.Blosc,
) -> Dict[str, Any]:
    grp = labels_root.create_group(tag)
    grp.create_dataset("zone", data=res["zone"], chunks=chunks_2d, compressor=compressor, dtype="u1")
    grp.create_dataset("zone_valid", data=res["zone_valid"], chunks=chunks_2d, compressor=compressor, dtype="bool")
    grp.create_dataset("hydro_obs", data=res["hydro_obs"], chunks=chunks_2d, compressor=compressor, dtype="f4")
    grp.create_dataset(
        "hydro_obs_valid", data=res["hydro_obs_valid"], chunks=chunks_2d, compressor=compressor, dtype="bool"
    )
    grp.create_dataset(
        "hydro_n_clear", data=res["hydro_n_clear"], chunks=chunks_2d, compressor=compressor, dtype="i2"
    )
    grp.attrs["min_clear_threshold"] = int(res["min_clear_threshold"])
    grp.attrs["n_scenes"] = int(res["n_scenes"])
    return {
        "n_scenes": int(res["n_scenes"]),
        "min_clear_threshold": int(res["min_clear_threshold"]),
        "class_counts": res["class_counts"],
        "ignore_breakdown": res["ignore_breakdown"],
    }

def build_site_dataset(
    raw_site_dir: Path,
    site_name: str,
    out_site_dir: Path,
    *,
    config: Optional[Dict[str, Any]] = None,
    fes_dir: Optional[Path] = None,
    fes_query: Any = None,
    coastal_ref: Optional[Tuple[float, float]] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    cfg = config if config is not None else load_dataset_config()
    raw_site_dir = Path(raw_site_dir)
    out_site_dir = Path(out_site_dir)

    sname_str = str(site_name)
    if (
        (not sname_str)
        or Path(sname_str).is_absolute()
        or Path(sname_str).name != sname_str
        or sname_str in (".", "..")
        or ("/" in sname_str)
        or ("\\" in sname_str)
    ):
        raise ValueError(
            f"Invalid site_name={site_name!r}: must be a single relative path component."
        )

    write_s2_refl, reserve_s2_ref_eval, s2_ref_cfg = _resolve_s2_ref_flags(cfg)
    is_ms_schema = bool(write_s2_refl or reserve_s2_ref_eval)
    zarr_path = out_site_dir / f"{sname_str}.zarr"
    qc_json_path = out_site_dir / "qc_manifest.json"
    splits_json_path = out_site_dir / "splits_and_coverage.json"
    stats_npz_path = out_site_dir / "train_stats.npz"

    if is_ms_schema:
        for dest_p in (out_site_dir, zarr_path, qc_json_path, splits_json_path, stats_npz_path):
            _guard_not_legacy_processed_dir(dest_p, is_site_dir=True)
    schema_version = "tdt_ms_v1" if is_ms_schema else "tdt_dataset_v1"

    if any(p.exists() for p in (zarr_path, qc_json_path, splits_json_path, stats_npz_path)):
        if not overwrite:
            raise FileExistsError(
                f"Output artifacts already exist under {out_site_dir}; pass overwrite=True to rebuild."
            )

    if coastal_ref is not None:
        ref_lon, ref_lat = float(coastal_ref[0]), float(coastal_ref[1])
    elif site_name in cfg.get("coastal_refs", {}):
        pair = cfg["coastal_refs"][site_name]
        ref_lon, ref_lat = float(pair[0]), float(pair[1])
    elif site_name in SITE_COASTAL_REFS:
        ref_lon, ref_lat = SITE_COASTAL_REFS[site_name]
    else:
        raise ValueError(
            f"No offshore coastal_ref configured for site={site_name!r}; "
            "specify `coastal_ref=(lon, lat)` or add to config `coastal_refs`."
        )

    q = fes_query
    if q is None:
        resolved_fes_dir = Path(fes_dir) if fes_dir is not None else Path(cfg["paths"]["fes_dir"])
        if not (resolved_fes_dir / "ocean_tide.yaml").exists():
            raise FileNotFoundError(f"FES2022 ocean_tide.yaml not found in {resolved_fes_dir}")
        q = FES2022Query(str(resolved_fes_dir))

    audit_cfg = cfg["audit"]
    audit_report = audit_site(
        raw_site_dir,
        site_name,
        fes_dir=None,
        stride=int(audit_cfg.get("stride", 1)),
        fes_query=q,
    )
    optical_summary_prefixes = ("[S2_LOW_CLEAR6]", "[S2_NO_USABLE]")
    structural_issues = [
        iss
        for iss in audit_report["issues"]
        if not str(iss).startswith(optical_summary_prefixes)
    ]
    if bool(audit_cfg.get("require_pass", True)) and structural_issues:
        raise RuntimeError(f"ingestion QC structural audit failed for {site_name}: {structural_issues}")

    s2_qc_by_date: Dict[str, Dict[str, Any]] = {
        str(x["date_str"]): x for x in audit_report["s2_audit"]["scene_qc"]
    }

    aux_tif = raw_site_dir / f"{site_name}_Aux_10m.tif"
    s1_tif = raw_site_dir / f"{site_name}_S1_stack.tif"
    s1_csv = raw_site_dir / f"{site_name}_S1_meta.csv"
    s2_csv = raw_site_dir / f"{site_name}_S2_meta.csv"
    s2_tifs = sorted(raw_site_dir.glob(f"{site_name}_S2_batch*.tif"))

    with rasterio.open(aux_tif) as src_aux:
        ref_meta = (
            str(src_aux.crs),
            (int(src_aux.height), int(src_aux.width)),
            tuple(round(v, 4) for v in src_aux.transform[:6]),
        )
        aux_bmap = _band_name_map(src_aux)
        wc = src_aux.read(aux_bmap["worldcover_2021"]).astype(np.int16)
        murray = src_aux.read(aux_bmap["murray_tidal_flat"]).astype(np.int16)
        jrc = src_aux.read(aux_bmap["jrc_water_occ"]).astype(np.int16)
        dem_raw = src_aux.read(aux_bmap["cop_dem_cm"]).astype(np.int16)
    height, width = ref_meta[1]

    cc_cfg = cfg["coastal_conn"]
    conn_res = compute_coastal_connectivity(
        wc,
        murray,
        jrc,
        dem_raw,
        seed_min_px=int(cc_cfg["seed_min_px"]),
        seed_min_jrc_mean=float(cc_cfg["seed_min_jrc_mean"]),
        fallback_min_jrc_mean=float(cc_cfg["fallback_min_jrc_mean"]),
        low_dem_max_m=float(cc_cfg["low_dem_max_m"]),
        jrc_open_water_min=float(cc_cfg["jrc_open_water_min"]),
        jrc_conduct_min=float(cc_cfg["jrc_conduct_min"]),
        dem_nodata=int(cc_cfg["dem_nodata"]),
        dem_scale=float(cc_cfg["dem_scale"]),
        pixel_size_m=float(cc_cfg["pixel_size_m"]),
    )
    coastal_seed = conn_res["coastal_seed"]
    coastal_conn = conn_res["coastal_conn"]
    dist_to_water_m = conn_res["dist_to_water_m"]
    dem_m = conn_res["dem_m"]
    seed_audit = conn_res["seed_audit"]

    sp_cfg = cfg["spatial_split"]
    strip_axis = select_static_strip_axis(wc == 95)
    buffer_px = int(sp_cfg["buffer_px"])
    patch_size = int(sp_cfg["patch_size"])
    stride_train = int(sp_cfg["stride_train"])
    stride_eval = int(sp_cfg["stride_eval"])
    strip_res = build_spatial_strip_masks(
        height,
        width,
        axis=strip_axis,
        buffer_px=buffer_px,
        strip_pattern=tuple(sp_cfg["strip_pattern"]),
    )
    safe_masks = strip_res["safe_masks"]
    patches_by_split = extract_split_patches(
        safe_masks,
        patch_size=patch_size,
        stride_train=stride_train,
        stride_eval=stride_eval,
    )
    buffer_check = verify_cross_split_buffer(
        patches_by_split, patch_size=patch_size, min_buffer_px=buffer_px
    )
    loso_train_patches = extract_full_roi_patches(height, width, patch_size=patch_size, stride=stride_train)
    loso_test_patches = extract_full_roi_patches(height, width, patch_size=patch_size, stride=stride_eval)

    s1_rows = sorted(_read_csv_rows(s1_csv), key=lambda r: int(float(r["scene_idx"])))
    parse_issues: List[str] = []
    parse_warnings: List[str] = []
    s2_open: Dict[Any, Tuple[rasterio.DatasetReader, Dict[str, int]]] = {}

    try:
        merged_s2, s2_open, _ = _load_s2_catalog(
            raw_site_dir, site_name, s2_csv, s2_tifs, ref_meta, parse_issues, parse_warnings
        )
        if parse_issues:
            raise RuntimeError(f"S2 catalog load failed for {site_name}: {parse_issues}")

        s1_mjd = _parse_scene_mjd(s1_rows, f"{site_name}_S1", parse_issues)
        s2_all_rows = [e["row"] for e in merged_s2]
        s2_all_mjd = _parse_scene_mjd(s2_all_rows, f"{site_name}_S2", parse_issues)
        if parse_issues:
            raise RuntimeError(f"Timestamp parsing failed for {site_name}: {parse_issues}")

        lag_cfg = cfg["tidal_lag"]
        half_win_h = float(lag_cfg.get("dh_dt_half_window_h", 0.5))

        s1_h_off, s1_dh_off, s1_flags_off = query_tide_and_rate(
            q, ref_lon, ref_lat, s1_mjd, lag_h=0.0, half_window_h=half_win_h
        )
        s2_all_h_off, s2_all_dh_off, s2_all_flags_off = query_tide_and_rate(
            q, ref_lon, ref_lat, s2_all_mjd, lag_h=0.0, half_window_h=half_win_h
        )
        nan_s1 = int((~(np.isfinite(s1_h_off) & np.isfinite(s1_dh_off))).sum())
        nan_s2 = int((~(np.isfinite(s2_all_h_off) & np.isfinite(s2_all_dh_off))).sum())
        if nan_s1 > 0 or nan_s2 > 0:
            raise RuntimeError(
                f"[TIDE_NAN] Offshore tide query produced non-finite values for {site_name} "
                f"(S1={nan_s1}/{len(s1_h_off)}, S2={nan_s2}/{len(s2_all_h_off)})."
            )
        astro_tide_ref = compute_astronomical_tide_ref(
            q,
            ref_lon,
            ref_lat,
            start_utc=str(lag_cfg.get("astro_ref_start_utc", "2022-01-01T00:00:00Z")),
            n_hours=int(lag_cfg.get("astro_ref_hours", 17520)),
            half_window_h=half_win_h,
        )

        tmp_cfg = cfg["temporal_split"]
        ratios_cfg = tmp_cfg["ratios"]
        temporal_res = assign_temporal_blocks_metadata_only(
            s1_mjd=s1_mjd,
            s2_mjd=s2_all_mjd,
            h_off_s1=s1_h_off,
            h_off_s2=s2_all_h_off,
            block_days=float(tmp_cfg["block_days"]),
            ratios=(float(ratios_cfg["train"]), float(ratios_cfg["val"]), float(ratios_cfg["test"])),
        )
        s1_splits = temporal_res["s1_splits"]
        s2_splits = temporal_res["s2_splits"]

        n_s2_all = len(merged_s2)
        s2_mjd = s2_all_mjd
        s2_h_off = s2_all_h_off
        s2_dh_off = s2_all_dh_off
        s2_flags_off = s2_all_flags_off
        s2_scene_ids = [
            f"{str(entry['row']['band_prefix']).strip()}_{str(entry['date_str'])}"
            for entry in merged_s2
        ]
        s2_utc_isos = [str(entry["row"].get("utc_iso") or "") for entry in merged_s2]
        s2_date_strs = [str(entry["date_str"]) for entry in merged_s2]
        s2_sources = [str(entry["source"]) for entry in merged_s2]
        s2_qc_tiers_full_roi = [
            str(s2_qc_by_date[str(entry["date_str"])]["qc_tier"]) for entry in merged_s2
        ]

        s1_scene_ids: List[str] = []
        s1_utc_isos: List[str] = []
        s1_orbit_passes: List[str] = []
        s1_rel_orbits: List[str] = []
        s1_manifest_scenes: List[Dict[str, Any]] = []
        for idx, row in enumerate(s1_rows):
            b_vv = row["band_vv"].strip()
            sid_str = b_vv[:-3] if b_vv.endswith("_VV") else b_vv
            iso_str = str(row.get("utc_iso") or "")
            s1_scene_ids.append(sid_str)
            s1_utc_isos.append(iso_str)
            s1_orbit_passes.append(str(row.get("orbit_pass") or ""))
            s1_rel_orbits.append(str(row.get("rel_orbit") or ""))
            s1_manifest_scenes.append({
                "zarr_idx": idx,
                "scene_id": sid_str,
                "utc_iso": iso_str,
                "time_start_ms": row.get("time_start_ms"),
                "mjd": float(s1_mjd[idx]),
                "orbit_pass": str(row.get("orbit_pass") or ""),
                "rel_orbit": str(row.get("rel_orbit") or ""),
                "temporal_split": s1_splits[idx],
                "temporal_block_id": int(temporal_res["s1_block_ids"][idx]),
            })

        train_space = safe_masks["train"]
        val_space = safe_masks["val"]
        test_space = safe_masks["test"]
        lbl_cfg = cfg["labels"]
        refl_scale = float(lbl_cfg["s2_refl_scale"])
        upland_dem_min_m = float(SITE_UPLAND_DEM_MIN_M.get(site_name, 5.0))

        precomputed_qc_tr: Dict[int, Dict[str, Any]] = {}
        ref_eval_s2_idx: Optional[int] = None
        s2_ref_eval_info: Optional[Dict[str, Any]] = None
        if reserve_s2_ref_eval:
            pre_tiers_tr: List[str] = ["exclude"] * n_s2_all
            pre_c6_tr: List[float] = [0.0] * n_s2_all
            for u, entry in enumerate(merged_s2):
                if s2_splits[u] != "train":
                    continue
                ds, bmap = s2_open[entry["raster_key"]]
                pref = str(entry["row"]["band_prefix"]).strip()
                b2_p = ds.read(bmap[f"{pref}_B2"])
                b3_p = ds.read(bmap[f"{pref}_B3"])
                b4_p = ds.read(bmap[f"{pref}_B4"])
                b8_p = ds.read(bmap[f"{pref}_B8"])
                b11_p = ds.read(bmap[f"{pref}_B11"])
                b12_p = ds.read(bmap[f"{pref}_B12"])
                scl_p = ds.read(bmap[f"{pref}_SCL"])
                qc_tr_u = evaluate_s2_scene_qc_on_mask(
                    b2_p, b3_p, b4_p, b8_p, b11_p, b12_p, scl_p, wc, jrc, dem_m,
                    domain_mask=train_space, upland_dem_min_m=upland_dem_min_m, refl_scale=refl_scale,
                )
                precomputed_qc_tr[u] = qc_tr_u
                pre_tiers_tr[u] = str(qc_tr_u["qc_tier"])
                pre_c6_tr[u] = float(qc_tr_u["clear6_frac"])

            s2_ref_eval_info = select_s2_ref_eval_scene(
                s2_split_ids=[SPLIT_TO_ID[s] for s in s2_splits],
                s2_qc_tiers_train_space=pre_tiers_tr,
                s2_clear6_frac_train_space=pre_c6_tr,
                s2_h_offshore_m=s2_h_off,
                s2_dh_dt_offshore_mh=s2_dh_off,
                s2_scene_ids=s2_scene_ids,
                s2_mjd=s2_mjd,
                min_clear6_frac=float(s2_ref_cfg.get("min_clear6_frac", 0.90)),
                relaxed_clear6_frac=float(s2_ref_cfg.get("relaxed_clear6_frac", 0.80)),
                min_dh_dt_mh=float(s2_ref_cfg.get("min_dh_dt_mh", -0.15)),
            )
            ref_eval_s2_idx = int(s2_ref_eval_info["zarr_idx"])

        if overwrite:
            if zarr_path.exists():
                shutil.rmtree(zarr_path)
            for stale_p in (qc_json_path, splits_json_path, stats_npz_path):
                if stale_p.exists():
                    stale_p.unlink()
        out_site_dir.mkdir(parents=True, exist_ok=True)

        zarr_cfg = cfg["zarr"]
        compressor = _make_compressor(zarr_cfg)
        chunk_hw = int(zarr_cfg.get("chunk_hw", 128))
        ch_h = min(chunk_hw, height)
        ch_w = min(chunk_hw, width)
        chunks_2d = (ch_h, ch_w)

        root = zarr.open_group(str(zarr_path), mode="w")
        root.attrs["site"] = site_name
        root.attrs["schema_version"] = schema_version
        root.attrs["height"] = int(height)
        root.attrs["width"] = int(width)
        root.attrs["crs"] = ref_meta[0]
        root.attrs["transform"] = list(ref_meta[2])
        root.attrs["coastal_ref_lonlat"] = [ref_lon, ref_lat]
        root.attrs["astro_tide_ref"] = astro_tide_ref
        if reserve_s2_ref_eval and ref_eval_s2_idx is not None:
            root.attrs["s2_ref_eval_idx"] = int(ref_eval_s2_idx)

        probe_mask, probe_source = select_train_intertidal_probe_mask(
            train_space=train_space,
            coastal_conn=coastal_conn,
            wc=wc,
            murray=murray,
            jrc=jrc,
            min_probe_px=int(lag_cfg["min_probe_px"]),
        )
        probe_px = int(probe_mask.sum())
        min_scene_probe_px = max(5, min(100, int(0.1 * probe_px))) if probe_px > 0 else 5

        probe_cands = get_intertidal_probe_candidates(train_space, coastal_conn, wc, murray, jrc)
        sens_probes = {
            k: probe_cands[k]
            for k in ("jrc_10_90_intertidal", "murray_non_perm_intertidal")
            if int(probe_cands[k].sum()) >= 5
        }
        sens_min_px = {
            k: max(5, min(100, int(0.1 * int(m.sum())))) for k, m in sens_probes.items()
        }

        s1_cfg = cfg["s1"]
        s1_sentinel = int(s1_cfg["nodata_int16"])
        s1_scale = float(s1_cfg["scale"])
        n_s1 = len(s1_rows)

        g_s1 = root.create_group("s1")
        z_s1_raw = g_s1.create_dataset(
            "raw_int16",
            shape=(n_s1, 2, height, width),
            chunks=(1, 2, ch_h, ch_w),
            dtype="i2",
            compressor=compressor,
        )

        s1_sum = np.zeros(2, dtype=np.float64)
        s1_sum_sq = np.zeros(2, dtype=np.float64)
        s1_count = np.zeros(2, dtype=np.int64)
        s1_train_mjd_list: List[float] = []
        s1_train_probe_neg_vv_list: List[float] = []
        s1_sens_neg_vv: Dict[str, List[float]] = {k: [] for k in sens_probes}

        with rasterio.open(s1_tif) as src_s1:
            s1_bmap = _band_name_map(src_s1)
            for t, row in enumerate(s1_rows):
                vv_raw = src_s1.read(s1_bmap[row["band_vv"].strip()]).astype(np.int16)
                vh_raw = src_s1.read(s1_bmap[row["band_vh"].strip()]).astype(np.int16)
                pair_raw = np.stack([vv_raw, vh_raw], axis=0)
                z_s1_raw[t] = pair_raw

                if s1_splits[t] == "train":
                    db, s1_valid = decode_s1_db_and_valid(
                        pair_raw, sentinel=s1_sentinel, scale=s1_scale, reduce_channel_axis=0
                    )
                    tr_v = train_space & s1_valid
                    if tr_v.any():
                        cnt = int(tr_v.sum())
                        for c in range(2):
                            vals = db[c, tr_v].astype(np.float64)
                            s1_sum[c] += float(vals.sum())
                            s1_sum_sq[c] += float(np.square(vals).sum())
                            s1_count[c] += cnt

                    pr_v = probe_mask & s1_valid
                    s1_train_mjd_list.append(float(s1_mjd[t]))
                    if int(pr_v.sum()) >= min_scene_probe_px:
                        s1_train_probe_neg_vv_list.append(float(-np.mean(db[0, pr_v].astype(np.float64))))
                    else:
                        s1_train_probe_neg_vv_list.append(float("nan"))

                    for sk, smask in sens_probes.items():
                        sv = smask & s1_valid
                        if int(sv.sum()) >= sens_min_px[sk]:
                            s1_sens_neg_vv[sk].append(float(-np.mean(db[0, sv].astype(np.float64))))
                        else:
                            s1_sens_neg_vv[sk].append(float("nan"))

        if tuple(S2_REFL_BANDS) != S2_REFL_BAND_ORDER:
            raise ValueError(
                f"Unexpected S2_REFL_BANDS order {S2_REFL_BANDS}; expected {S2_REFL_BAND_ORDER}."
            )
        s2_refl_sentinel = int(s2_ref_cfg.get("refl_nodata_int16", S2_REFL_NODATA_INT16))
        s2_refl_int16_scale = float(s2_ref_cfg.get("refl_int16_scale", S2_REFL_INT16_SCALE))
        s2_refl_int16_max = int(s2_ref_cfg.get("refl_int16_max", S2_REFL_INT16_MAX))

        g_s2 = root.create_group("s2")
        z_s2_water = g_s2.create_dataset(
            "s2_water_mask",
            shape=(n_s2_all, height, width),
            chunks=(1, ch_h, ch_w),
            dtype="u1",
            compressor=compressor,
        )
        z_s2_refl = (
            g_s2.create_dataset(
                "refl_int16",
                shape=(n_s2_all, 6, height, width),
                chunks=(1, 6, ch_h, ch_w),
                dtype="i2",
                compressor=compressor,
            )
            if write_s2_refl
            else None
        )

        def _empty_acc() -> Dict[str, Any]:
            return {
                "c_cnt": np.zeros((height, width), dtype=np.int16),
                "w_cnt": np.zeros((height, width), dtype=np.int16),
                "ndvi_sum": np.zeros((height, width), dtype=np.float32),
                "n_scenes": 0,
            }

        acc_train_u = _empty_acc()
        acc_train_c = _empty_acc()
        acc_val_u = _empty_acc()
        acc_val_c = _empty_acc()
        acc_test_st_u = _empty_acc()
        acc_test_st_c = _empty_acc()
        acc_test_db_u = _empty_acc()
        acc_test_db_c = _empty_acc()
        acc_loso_u = _empty_acc()
        acc_loso_c = _empty_acc()

        s2_sum = np.zeros(len(S2_REFL_BANDS), dtype=np.float64)
        s2_sum_sq = np.zeros(len(S2_REFL_BANDS), dtype=np.float64)
        s2_count = np.zeros(len(S2_REFL_BANDS), dtype=np.int64)
        s2_refl_sum = np.zeros(len(S2_REFL_BAND_ORDER), dtype=np.float64)
        s2_refl_sum_sq = np.zeros(len(S2_REFL_BAND_ORDER), dtype=np.float64)
        s2_refl_count = np.zeros(len(S2_REFL_BAND_ORDER), dtype=np.int64)
        s2_train_mjd_list: List[float] = []
        s2_train_probe_wf_list: List[float] = []
        s2_sens_wf: Dict[str, List[float]] = {k: [] for k in sens_probes}
        train_usable_s2_entries: List[Dict[str, Any]] = []

        s2_qc_tiers_train_space: List[str] = []
        s2_qc_tiers_val_space: List[str] = []
        s2_qc_tiers_test_space: List[str] = []
        s2_clear6_frac_train_space: List[float] = []
        s2_manifest_scenes: List[Dict[str, Any]] = []

        for u, entry in enumerate(merged_s2):
            ds, bmap = s2_open[entry["raster_key"]]
            pref = str(entry["row"]["band_prefix"]).strip()
            for req_b in S2_REFL_BAND_ORDER + ("SCL",):
                if f"{pref}_{req_b}" not in bmap:
                    raise KeyError(
                        f"Missing required S2 band '{pref}_{req_b}' for site={site_name}, scene_idx={u}."
                    )
            b2 = ds.read(bmap[f"{pref}_B2"])
            b3 = ds.read(bmap[f"{pref}_B3"])
            b4 = ds.read(bmap[f"{pref}_B4"])
            b8 = ds.read(bmap[f"{pref}_B8"])
            b11 = ds.read(bmap[f"{pref}_B11"])
            b12 = ds.read(bmap[f"{pref}_B12"])
            scl = ds.read(bmap[f"{pref}_SCL"])

            if u in precomputed_qc_tr:
                qc_tr = precomputed_qc_tr[u]
            else:
                qc_tr = evaluate_s2_scene_qc_on_mask(
                    b2, b3, b4, b8, b11, b12, scl, wc, jrc, dem_m,
                    domain_mask=train_space, upland_dem_min_m=upland_dem_min_m, refl_scale=refl_scale,
                )
            qc_va = evaluate_s2_scene_qc_on_mask(
                b2, b3, b4, b8, b11, b12, scl, wc, jrc, dem_m,
                domain_mask=val_space, upland_dem_min_m=upland_dem_min_m, refl_scale=refl_scale,
            )
            qc_te = evaluate_s2_scene_qc_on_mask(
                b2, b3, b4, b8, b11, b12, scl, wc, jrc, dem_m,
                domain_mask=test_space, upland_dem_min_m=upland_dem_min_m, refl_scale=refl_scale,
            )
            tier_tr = str(qc_tr["qc_tier"])
            tier_va = str(qc_va["qc_tier"])
            tier_te = str(qc_te["qc_tier"])
            tier_full = s2_qc_tiers_full_roi[u]
            s2_qc_tiers_train_space.append(tier_tr)
            s2_qc_tiers_val_space.append(tier_va)
            s2_qc_tiers_test_space.append(tier_te)
            s2_clear6_frac_train_space.append(float(qc_tr["clear6_frac"]))

            is_reserved_ref = bool(
                reserve_s2_ref_eval and ref_eval_s2_idx is not None and u == ref_eval_s2_idx
            )

            dstr = s2_date_strs[u]
            qc_rec_full = s2_qc_by_date[dstr]
            scene_manifest_rec: Dict[str, Any] = {
                "zarr_idx": u,
                "scene_id": s2_scene_ids[u],
                "date_str": dstr,
                "utc_iso": s2_utc_isos[u],
                "time_start_ms": entry["row"].get("time_start_ms"),
                "mjd": float(s2_mjd[u]),
                "source": s2_sources[u],
                "band_prefix": pref,
                "temporal_split": s2_splits[u],
                "temporal_block_id": int(temporal_res["s2_block_ids"][u]),
                "qc_tier": tier_full,
                "qc_flags": list(qc_rec_full.get("qc_flags", [])),
                "qc_tier_train_space": tier_tr,
                "qc_flags_train_space": list(qc_tr["qc_flags"]),
                "qc_tier_val_space": tier_va,
                "qc_tier_test_space": tier_te,
                "clear6_frac": qc_rec_full.get("clear6_frac"),
                "clear6_frac_train_space": qc_tr["clear6_frac"],
                "upland_b2_med": qc_rec_full.get("upland_b2_med"),
                "deep_water_b11_med": qc_rec_full.get("deep_water_b11_med"),
                "usable": tier_full != "exclude",
                "usable_train_space": tier_tr != "exclude",
            }
            if reserve_s2_ref_eval:
                scene_manifest_rec["is_s2_ref_eval"] = is_reserved_ref
            s2_manifest_scenes.append(scene_manifest_rec)

            refl_i16: Optional[np.ndarray] = None
            if z_s2_refl is not None:
                refl_i16, _rad_valid = encode_s2_refl_int16(
                    b2, b3, b4, b8, b11, b12, scl,
                    refl_scale=refl_scale,
                    sentinel=s2_refl_sentinel,
                    int16_scale=s2_refl_int16_scale,
                    max_int16=s2_refl_int16_max,
                )
                z_s2_refl[u] = refl_i16

            s2_res = compute_s2_scene_water_and_ndvi(
                b2, b3, b4, b8, b11, b12, scl,
                coastal_conn=coastal_conn,
                wc=wc,
                refl_scale=refl_scale,
                mndwi_water_min=float(lbl_cfg["mndwi_water_min"]),
                vis_mean_max=float(lbl_cfg["vis_mean_max"]),
            )
            z_s2_water[u] = s2_res["s2_water_mask"]

            if is_reserved_ref:
                continue

            clear6 = s2_res["clear6"]
            water_raw = s2_res["water_raw"]
            ndvi = s2_res["ndvi"]
            sp_u = s2_splits[u]

            c_u = clear6.astype(np.int16)
            w_u = water_raw.astype(np.int16)
            ndvi_c = np.where(clear6, ndvi, np.float32(0.0))

            if sp_u == "train" and tier_tr != "exclude":
                acc_train_u["c_cnt"] += c_u
                acc_train_u["w_cnt"] += w_u
                acc_train_u["ndvi_sum"] += ndvi_c
                acc_train_u["n_scenes"] += 1
                if tier_tr == "clean":
                    acc_train_c["c_cnt"] += c_u
                    acc_train_c["w_cnt"] += w_u
                    acc_train_c["ndvi_sum"] += ndvi_c
                    acc_train_c["n_scenes"] += 1

                train_usable_s2_entries.append(entry)
                tr_c = train_space & clear6
                if tr_c.any():
                    cnt = int(tr_c.sum())
                    for ci, band_arr in enumerate((b2, b3, b4, b8, b11, b12)):
                        vals = band_arr[tr_c].astype(np.float64) * refl_scale
                        s2_sum[ci] += float(vals.sum())
                        s2_sum_sq[ci] += float(np.square(vals).sum())
                        s2_count[ci] += cnt

                if refl_i16 is not None:
                    refl_dec, dec_valid = decode_s2_refl_and_valid(
                        refl_i16,
                        sentinel=s2_refl_sentinel,
                        scale=1.0 / s2_refl_int16_scale,
                        reduce_channel_axis=0,
                    )
                    tr_r = train_space & dec_valid
                    if tr_r.any():
                        cnt_r = int(tr_r.sum())
                        for ci in range(6):
                            vals_r = refl_dec[ci, tr_r].astype(np.float64)
                            s2_refl_sum[ci] += float(vals_r.sum())
                            s2_refl_sum_sq[ci] += float(np.square(vals_r).sum())
                            s2_refl_count[ci] += cnt_r

                pr_c = probe_mask & clear6
                s2_train_mjd_list.append(float(s2_mjd[u]))
                if int(pr_c.sum()) >= min_scene_probe_px:
                    s2_train_probe_wf_list.append(float(np.mean(water_raw[pr_c])))
                else:
                    s2_train_probe_wf_list.append(float("nan"))

                for sk, smask in sens_probes.items():
                    sc = smask & clear6
                    if int(sc.sum()) >= sens_min_px[sk]:
                        s2_sens_wf[sk].append(float(np.mean(water_raw[sc])))
                    else:
                        s2_sens_wf[sk].append(float("nan"))

            if sp_u in ("train", "val") and tier_va != "exclude":
                acc_val_u["c_cnt"] += c_u
                acc_val_u["w_cnt"] += w_u
                acc_val_u["ndvi_sum"] += ndvi_c
                acc_val_u["n_scenes"] += 1
                if tier_va == "clean":
                    acc_val_c["c_cnt"] += c_u
                    acc_val_c["w_cnt"] += w_u
                    acc_val_c["ndvi_sum"] += ndvi_c
                    acc_val_c["n_scenes"] += 1

            if tier_te != "exclude":
                acc_test_st_u["c_cnt"] += c_u
                acc_test_st_u["w_cnt"] += w_u
                acc_test_st_u["ndvi_sum"] += ndvi_c
                acc_test_st_u["n_scenes"] += 1
                if tier_te == "clean":
                    acc_test_st_c["c_cnt"] += c_u
                    acc_test_st_c["w_cnt"] += w_u
                    acc_test_st_c["ndvi_sum"] += ndvi_c
                    acc_test_st_c["n_scenes"] += 1
                if sp_u == "test":
                    acc_test_db_u["c_cnt"] += c_u
                    acc_test_db_u["w_cnt"] += w_u
                    acc_test_db_u["ndvi_sum"] += ndvi_c
                    acc_test_db_u["n_scenes"] += 1
                    if tier_te == "clean":
                        acc_test_db_c["c_cnt"] += c_u
                        acc_test_db_c["w_cnt"] += w_u
                        acc_test_db_c["ndvi_sum"] += ndvi_c
                        acc_test_db_c["n_scenes"] += 1

            if tier_full != "exclude":
                acc_loso_u["c_cnt"] += c_u
                acc_loso_u["w_cnt"] += w_u
                acc_loso_u["ndvi_sum"] += ndvi_c
                acc_loso_u["n_scenes"] += 1
                if tier_full == "clean":
                    acc_loso_c["c_cnt"] += c_u
                    acc_loso_c["w_cnt"] += w_u
                    acc_loso_c["ndvi_sum"] += ndvi_c
                    acc_loso_c["n_scenes"] += 1

        static_canopy_prior = _compute_static_canopy_prior_chunked(
            train_usable_s2_entries,
            s2_open=s2_open,
            height=height,
            width=width,
            refl_scale=refl_scale,
        )
    finally:
        for ds, _ in s2_open.values():
            ds.close()

    lag_fit_kwargs = dict(
        lag_min_h=float(lag_cfg["lag_min_h"]),
        lag_max_h=float(lag_cfg["lag_max_h"]),
        lag_step_h=float(lag_cfg["lag_step_h"]),
        min_s2_scenes=int(lag_cfg["min_s2_scenes"]),
        min_s1_scenes=int(lag_cfg["min_s1_scenes"]),
        min_identifiable_score=float(lag_cfg.get("min_identifiable_score", 0.25)),
        min_margin_over_zero=float(lag_cfg.get("min_margin_over_zero", 0.05)),
        max_sensor_peak_diff_h=float(lag_cfg.get("max_sensor_peak_diff_h", 1.5)),
        min_sensor_peak_score=float(lag_cfg.get("min_sensor_peak_score", 0.15)),
    )
    lag_res = fit_train_only_tidal_lag(
        fes_query=q,
        lon=ref_lon,
        lat=ref_lat,
        s2_train_mjd=np.asarray(s2_train_mjd_list, dtype=np.float64),
        s2_train_probe_water_frac=np.asarray(s2_train_probe_wf_list, dtype=np.float64),
        s1_train_mjd=np.asarray(s1_train_mjd_list, dtype=np.float64),
        s1_train_probe_neg_vv=np.asarray(s1_train_probe_neg_vv_list, dtype=np.float64),
        probe_source=probe_source,
        probe_px=probe_px,
        **lag_fit_kwargs,
    )
    probe_sensitivity: Dict[str, Any] = {}
    for sk, smask in sens_probes.items():
        sres = fit_train_only_tidal_lag(
            fes_query=q,
            lon=ref_lon,
            lat=ref_lat,
            s2_train_mjd=np.asarray(s2_train_mjd_list, dtype=np.float64),
            s2_train_probe_water_frac=np.asarray(s2_sens_wf[sk], dtype=np.float64),
            s1_train_mjd=np.asarray(s1_train_mjd_list, dtype=np.float64),
            s1_train_probe_neg_vv=np.asarray(s1_sens_neg_vv[sk], dtype=np.float64),
            probe_source=sk,
            probe_px=int(smask.sum()),
            **lag_fit_kwargs,
        )
        probe_sensitivity[sk] = {
            "probe_px": int(smask.sum()),
            "tau_train_h": sres["tau_train_h"],
            "raw_peak_lag_h": sres["raw_peak_lag_h"],
            "lag_identified": sres["lag_identified"],
            "fallback_reasons": sres["fallback_reasons"],
            "best_score": sres["best_score"],
            "score_at_zero": sres["score_at_zero"],
            "s2_peak_lag_h": sres["s2_peak_lag_h"],
            "s1_peak_lag_h": sres["s1_peak_lag_h"],
        }
    lag_res["probe_sensitivity"] = probe_sensitivity

    tau_train_h = float(lag_res["tau_train_h"])
    root.attrs["tau_train_h"] = tau_train_h
    root.attrs["lag_identified"] = bool(lag_res["lag_identified"])

    if abs(tau_train_h) <= 1e-12:
        s1_h_eff, s1_dh_eff, s1_flags_eff = s1_h_off.copy(), s1_dh_off.copy(), s1_flags_off.copy()
        s2_h_eff, s2_dh_eff, s2_flags_eff = s2_h_off.copy(), s2_dh_off.copy(), s2_flags_off.copy()
    else:
        s1_h_eff, s1_dh_eff, s1_flags_eff = query_tide_and_rate(
            q, ref_lon, ref_lat, s1_mjd, lag_h=tau_train_h, half_window_h=half_win_h
        )
        s2_h_eff, s2_dh_eff, s2_flags_eff = query_tide_and_rate(
            q, ref_lon, ref_lat, s2_mjd, lag_h=tau_train_h, half_window_h=half_win_h
        )

    s1_split_ids = np.array([SPLIT_TO_ID[s] for s in s1_splits], dtype=np.int8)
    g_s1.create_dataset("mjd", data=s1_mjd, dtype="f8")
    g_s1.create_dataset("h_eff_m", data=s1_h_eff, dtype="f4")
    g_s1.create_dataset("dh_dt_mh", data=s1_dh_eff, dtype="f4")
    g_s1.create_dataset("fes_flags", data=s1_flags_eff, dtype="i2")
    g_s1.create_dataset("h_offshore_m", data=s1_h_off, dtype="f4")
    g_s1.create_dataset("dh_dt_offshore_mh", data=s1_dh_off, dtype="f4")
    g_s1.create_dataset("fes_flags_offshore", data=s1_flags_off, dtype="i2")
    g_s1.create_dataset("split_id", data=s1_split_ids, dtype="i1")
    g_s1.attrs["scene_ids"] = s1_scene_ids
    g_s1.attrs["utc_isos"] = s1_utc_isos
    g_s1.attrs["orbit_passes"] = s1_orbit_passes
    g_s1.attrs["rel_orbits"] = s1_rel_orbits
    g_s1.attrs["nodata_int16"] = s1_sentinel
    g_s1.attrs["scale"] = s1_scale
    g_s1.attrs["astro_tide_ref"] = astro_tide_ref

    s2_split_ids = np.array([SPLIT_TO_ID[s] for s in s2_splits], dtype=np.int8)
    g_s2.create_dataset("mjd", data=s2_mjd, dtype="f8")
    g_s2.create_dataset("h_eff_m", data=s2_h_eff, dtype="f4")
    g_s2.create_dataset("dh_dt_mh", data=s2_dh_eff, dtype="f4")
    g_s2.create_dataset("fes_flags", data=s2_flags_eff, dtype="i2")
    g_s2.create_dataset("h_offshore_m", data=s2_h_off, dtype="f4")
    g_s2.create_dataset("dh_dt_offshore_mh", data=s2_dh_off, dtype="f4")
    g_s2.create_dataset("fes_flags_offshore", data=s2_flags_off, dtype="i2")
    g_s2.create_dataset("split_id", data=s2_split_ids, dtype="i1")
    g_s2.attrs["scene_ids"] = s2_scene_ids
    g_s2.attrs["utc_isos"] = s2_utc_isos
    g_s2.attrs["date_strs"] = s2_date_strs
    g_s2.attrs["qc_tiers"] = s2_qc_tiers_full_roi
    g_s2.attrs["qc_tiers_train_space"] = s2_qc_tiers_train_space
    g_s2.attrs["qc_tiers_val_space"] = s2_qc_tiers_val_space
    g_s2.attrs["qc_tiers_test_space"] = s2_qc_tiers_test_space
    g_s2.attrs["clear6_frac_train_space"] = s2_clear6_frac_train_space
    g_s2.attrs["sources"] = s2_sources
    if write_s2_refl:
        g_s2.attrs["refl_bands"] = list(S2_REFL_BAND_ORDER)
        g_s2.attrs["refl_nodata_int16"] = int(s2_refl_sentinel)
        g_s2.attrs["refl_scale"] = float(1.0 / s2_refl_int16_scale)
        g_s2.attrs["refl_int16_scale"] = float(s2_refl_int16_scale)
        g_s2.attrs["refl_int16_max"] = int(s2_refl_int16_max)

    g_static = root.create_group("static")
    g_static.create_dataset("worldcover_2021", data=wc, chunks=chunks_2d, compressor=compressor, dtype="i2")
    g_static.create_dataset("murray_tidal_flat", data=murray, chunks=chunks_2d, compressor=compressor, dtype="i2")
    g_static.create_dataset("jrc_water_occ", data=jrc, chunks=chunks_2d, compressor=compressor, dtype="i2")
    g_static.create_dataset("cop_dem_m", data=dem_m, chunks=chunks_2d, compressor=compressor, dtype="f4")
    g_static.create_dataset("coastal_seed", data=coastal_seed, chunks=chunks_2d, compressor=compressor, dtype="bool")
    g_static.create_dataset("coastal_conn", data=coastal_conn, chunks=chunks_2d, compressor=compressor, dtype="bool")
    g_static.create_dataset(
        "dist_to_water_m", data=dist_to_water_m, chunks=chunks_2d, compressor=compressor, dtype="f4"
    )
    g_static.create_dataset(
        "spatial_split_raw", data=strip_res["raw_split"], chunks=chunks_2d, compressor=compressor, dtype="i1"
    )
    g_static.create_dataset(
        "spatial_split_safe", data=strip_res["safe_split"], chunks=chunks_2d, compressor=compressor, dtype="i1"
    )
    g_static.create_dataset(
        "static_canopy_prior",
        data=static_canopy_prior,
        chunks=(4, ch_h, ch_w),
        compressor=compressor,
        dtype="f4",
    )

    lbl_kwargs = dict(
        wc=wc,
        murray=murray,
        coastal_conn=coastal_conn,
        min_clear_abs=int(lbl_cfg["min_clear_abs"]),
        min_clear_frac=float(lbl_cfg["min_clear_frac"]),
        c0_hydro_min=float(lbl_cfg["c0_hydro_min"]),
        c1_hydro_min=float(lbl_cfg["c1_hydro_min"]),
        c1_min_water_cnt=int(lbl_cfg["c1_min_water_cnt"]),
        c1_ndvi_max=float(lbl_cfg["c1_ndvi_max"]),
        c2_hydro_min=float(lbl_cfg["c2_hydro_min"]),
        c2_min_water_cnt=int(lbl_cfg["c2_min_water_cnt"]),
    )

    label_specs = [
        ("train", acc_train_u, safe_masks["train"]),
        ("train_clean", acc_train_c, safe_masks["train"]),
        ("val_static", acc_val_u, safe_masks["val"]),
        ("val_static_clean", acc_val_c, safe_masks["val"]),
        ("test_static", acc_test_st_u, safe_masks["test"]),
        ("test_static_clean", acc_test_st_c, safe_masks["test"]),
        ("test_double", acc_test_db_u, safe_masks["test"]),
        ("test_double_clean", acc_test_db_c, safe_masks["test"]),
        ("loso_all", acc_loso_u, None),
        ("loso_all_clean", acc_loso_c, None),
    ]

    g_labels = root.create_group("labels")
    label_summaries: Dict[str, Any] = {}
    for tag, acc_src, sp_mask in label_specs:
        lres = compute_five_class_labels(
            acc_src["c_cnt"].astype(np.int32),
            acc_src["w_cnt"].astype(np.int32),
            acc_src["ndvi_sum"].astype(np.float64),
            int(acc_src["n_scenes"]),
            spatial_mask=sp_mask,
            **lbl_kwargs,
        )
        label_summaries[tag] = _write_label_group(g_labels, tag, lres, chunks_2d, compressor)

    s1_mean = np.where(s1_count > 0, s1_sum / np.maximum(s1_count, 1), 0.0)
    s1_var = np.where(s1_count > 0, np.maximum(s1_sum_sq / np.maximum(s1_count, 1) - s1_mean ** 2, 0.0), 1.0)
    s1_std = np.sqrt(s1_var)

    s2_mean = np.where(s2_count > 0, s2_sum / np.maximum(s2_count, 1), 0.0)
    s2_var = np.where(s2_count > 0, np.maximum(s2_sum_sq / np.maximum(s2_count, 1) - s2_mean ** 2, 0.0), 1.0)
    s2_std = np.sqrt(s2_var)

    s1_train_mask = s1_split_ids == SPLIT_TO_ID["train"]
    if int(np.isfinite(s1_h_eff[s1_train_mask]).sum()) >= 2:
        tr_h_eff, tr_dh_eff = s1_h_eff[s1_train_mask], s1_dh_eff[s1_train_mask]
        tr_h_off, tr_dh_off = s1_h_off[s1_train_mask], s1_dh_off[s1_train_mask]
    else:
        s2_train_usable_mask = np.array(
            [
                sp == "train"
                and qt != "exclude"
                and (not reserve_s2_ref_eval or idx != ref_eval_s2_idx)
                for idx, (sp, qt) in enumerate(zip(s2_splits, s2_qc_tiers_train_space))
            ],
            dtype=bool,
        )
        tr_h_eff = np.concatenate([s1_h_eff[s1_train_mask], s2_h_eff[s2_train_usable_mask]])
        tr_dh_eff = np.concatenate([s1_dh_eff[s1_train_mask], s2_dh_eff[s2_train_usable_mask]])
        tr_h_off = np.concatenate([s1_h_off[s1_train_mask], s2_h_off[s2_train_usable_mask]])
        tr_dh_off = np.concatenate([s1_dh_off[s1_train_mask], s2_dh_off[s2_train_usable_mask]])

    tide_eff_stats = _compute_tide_summary(tr_h_eff, tr_dh_eff)
    tide_off_stats = _compute_tide_summary(tr_h_off, tr_dh_off)

    stats_payload: Dict[str, Any] = {
        "s1_sum": s1_sum.astype(np.float64),
        "s1_sum_sq": s1_sum_sq.astype(np.float64),
        "s1_count": s1_count.astype(np.int64),
        "s1_mean": s1_mean.astype(np.float32),
        "s1_std": s1_std.astype(np.float32),
        "s2_sum": s2_sum.astype(np.float64),
        "s2_sum_sq": s2_sum_sq.astype(np.float64),
        "s2_count": s2_count.astype(np.int64),
        "s2_mean": s2_mean.astype(np.float32),
        "s2_std": s2_std.astype(np.float32),
        "tau_train_h": np.float64(tau_train_h),
        "h_mean": np.float64(tide_eff_stats["mean"]),
        "h_std": np.float64(tide_eff_stats["std"]),
        "dh_dt_std": np.float64(tide_eff_stats["dh_dt_std"]),
        "p05": np.float64(tide_eff_stats["p05"]),
        "p95": np.float64(tide_eff_stats["p95"]),
        "tide_eff_h_samples": tide_eff_stats["h_samples"],
        "tide_eff_dh_dt_samples": tide_eff_stats["dh_dt_samples"],
        "h_mean_offshore": np.float64(tide_off_stats["mean"]),
        "h_std_offshore": np.float64(tide_off_stats["std"]),
        "dh_dt_std_offshore": np.float64(tide_off_stats["dh_dt_std"]),
        "p05_offshore": np.float64(tide_off_stats["p05"]),
        "p95_offshore": np.float64(tide_off_stats["p95"]),
        "tide_off_h_samples": tide_off_stats["h_samples"],
        "tide_off_dh_dt_samples": tide_off_stats["dh_dt_samples"],
    }
    if write_s2_refl:
        s2_refl_mean = np.where(s2_refl_count > 0, s2_refl_sum / np.maximum(s2_refl_count, 1), 0.0)
        s2_refl_var = np.where(
            s2_refl_count > 0,
            np.maximum(s2_refl_sum_sq / np.maximum(s2_refl_count, 1) - s2_refl_mean ** 2, 0.0),
            1.0,
        )
        s2_refl_std = np.maximum(np.sqrt(s2_refl_var), 1e-4)
        stats_payload["s2_refl_sum"] = s2_refl_sum.astype(np.float64)
        stats_payload["s2_refl_sum_sq"] = s2_refl_sum_sq.astype(np.float64)
        stats_payload["s2_refl_count"] = s2_refl_count.astype(np.int64)
        stats_payload["s2_refl_mean"] = s2_refl_mean.astype(np.float32)
        stats_payload["s2_refl_std"] = s2_refl_std.astype(np.float32)
    np.savez(stats_npz_path, **stats_payload)

    dm_cfg = cfg["donor_matching"]
    donor_kwargs = dict(
        max_delta_h_m=float(dm_cfg["max_delta_h_m"]),
        max_delta_t_days=float(dm_cfg["max_delta_t_days"]),
        slack_dh_dt_mh=float(dm_cfg["slack_dh_dt_mh"]),
        dh_scale_m=float(dm_cfg["dh_scale_m"]),
        dt_scale_days=float(dm_cfg["dt_scale_days"]),
        min_eval_matched=int(dm_cfg.get("min_eval_matched", 2)),
        min_eval_unique_donors=int(dm_cfg.get("min_eval_unique_donors", 2)),
    )

    s2_tiers_by_split: Dict[str, List[str]] = {
        "train": s2_qc_tiers_train_space,
        "val": s2_qc_tiers_val_space,
        "test_double": s2_qc_tiers_test_space,
        "test_spatial": s2_qc_tiers_test_space,
        "loso_train": s2_qc_tiers_full_roi,
        "loso_test": s2_qc_tiers_full_roi,
    }

    def _run_split_donor_match(
        sp_key: str, s1_idx: List[int], s2_idx: List[int], use_offshore: bool, qc_filter: str
    ) -> Dict[str, Any]:
        h1 = s1_h_off if use_offshore else s1_h_eff
        dh1 = s1_dh_off if use_offshore else s1_dh_eff
        h2 = s2_h_off if use_offshore else s2_h_eff
        dh2 = s2_dh_off if use_offshore else s2_dh_eff
        tiers_src = s2_tiers_by_split[sp_key]
        return match_s1_to_s2_donors(
            s1_mjd=s1_mjd[s1_idx],
            s1_h=h1[s1_idx],
            s1_dh_dt=dh1[s1_idx],
            s1_scene_ids=[s1_scene_ids[i] for i in s1_idx],
            s2_mjd=s2_mjd[s2_idx],
            s2_h=h2[s2_idx],
            s2_dh_dt=dh2[s2_idx],
            s2_scene_ids=[s2_scene_ids[j] for j in s2_idx],
            s2_qc_tiers=[tiers_src[j] for j in s2_idx],
            s1_indices=s1_idx,
            s2_indices=s2_idx,
            s2_qc_filter=qc_filter,
            **donor_kwargs,
        )

    s1_idx_by_split = {
        "train": [i for i, s in enumerate(s1_splits) if s == "train"],
        "val": [i for i, s in enumerate(s1_splits) if s == "val"],
        "test_double": [i for i, s in enumerate(s1_splits) if s == "test"],
        "test_spatial": list(range(n_s1)),
        "loso_train": list(range(n_s1)),
        "loso_test": list(range(n_s1)),
    }
    def _exclude_ref_eval(indices: List[int]) -> List[int]:
        if reserve_s2_ref_eval and ref_eval_s2_idx is not None:
            return [j for j in indices if j != ref_eval_s2_idx]
        return indices

    s2_idx_by_split = {
        "train": _exclude_ref_eval([j for j, s in enumerate(s2_splits) if s == "train"]),
        "val": _exclude_ref_eval([j for j, s in enumerate(s2_splits) if s == "val"]),
        "test_double": _exclude_ref_eval([j for j, s in enumerate(s2_splits) if s == "test"]),
        "test_spatial": _exclude_ref_eval(list(range(n_s2_all))),
        "loso_train": _exclude_ref_eval(list(range(n_s2_all))),
        "loso_test": _exclude_ref_eval(list(range(n_s2_all))),
    }

    donor_matching: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for tide_mode, use_off in (("effective", False), ("offshore", True)):
        donor_matching[tide_mode] = {}
        for qc_filter in ("usable", "clean_only"):
            donor_matching[tide_mode][qc_filter] = {}
            for sp_key in ("train", "val", "test_double", "test_spatial", "loso_train", "loso_test"):
                donor_matching[tide_mode][qc_filter][sp_key] = _run_split_donor_match(
                    sp_key, s1_idx_by_split[sp_key], s2_idx_by_split[sp_key], use_offshore=use_off, qc_filter=qc_filter
                )

    n_s2_usable_full = sum(1 for t in s2_qc_tiers_full_roi if t != "exclude")
    qc_manifest: Dict[str, Any] = {
        "schema_version": schema_version,
        "site": site_name,
        "audit_passed": bool(audit_report["passed"]),
        "audit_issues": list(audit_report["issues"]),
        "audit_warnings": list(audit_report["warnings"]),
        "grid": audit_report["grid"],
        "s1_audit": audit_report["s1_audit"],
        "s2_summary": {
            "n_total": len(s2_manifest_scenes),
            "n_usable": n_s2_usable_full,
            "n_clean": sum(1 for t in s2_qc_tiers_full_roi if t == "clean"),
            "n_warn": sum(1 for t in s2_qc_tiers_full_roi if t == "warn"),
            "n_exclude": sum(1 for t in s2_qc_tiers_full_roi if t == "exclude"),
            "n_train_time_usable_train_space": sum(
                1 for sp, t in zip(s2_splits, s2_qc_tiers_train_space) if sp == "train" and t != "exclude"
            ),
            "n_train_time_clean_train_space": sum(
                1 for sp, t in zip(s2_splits, s2_qc_tiers_train_space) if sp == "train" and t == "clean"
            ),
        },
        "s1_scenes": s1_manifest_scenes,
        "s2_scenes": s2_manifest_scenes,
    }
    if reserve_s2_ref_eval and s2_ref_eval_info is not None:
        qc_manifest["s2_ref_eval"] = s2_ref_eval_info
    qc_json_path.write_text(json.dumps(qc_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    splits_and_coverage: Dict[str, Any] = {
        "schema_version": schema_version,
        "site": site_name,
        "grid": audit_report["grid"],
        "coastal_ref_lonlat": [ref_lon, ref_lat],
        "astro_tide_ref": astro_tide_ref,
        "seed_audit": seed_audit,
        "spatial_split": {
            "axis": strip_axis,
            "buffer_px": buffer_px,
            "patch_size": patch_size,
            "stride_train": stride_train,
            "stride_eval": stride_eval,
            "strip_pattern": strip_res["strip_pattern"],
            "strip_edges": strip_res["strip_edges"],
            "safe_px_counts": {k: int(v.sum()) for k, v in safe_masks.items()},
            "cross_split_buffer_check": buffer_check,
            "patches": {
                "train": [[int(y), int(x)] for y, x in patches_by_split["train"]],
                "val": [[int(y), int(x)] for y, x in patches_by_split["val"]],
                "test": [[int(y), int(x)] for y, x in patches_by_split["test"]],
                "loso_train": [[int(y), int(x)] for y, x in loso_train_patches],
                "loso_test": [[int(y), int(x)] for y, x in loso_test_patches],
            },
        },
        "temporal_split": {
            "block_days": temporal_res["block_days"],
            "mjd0": temporal_res["mjd0"],
            "tide_tertiles_m": temporal_res["tide_tertiles_m"],
            "min_train_test_gap_hours": temporal_res["min_train_test_gap_hours"],
            "min_train_val_gap_hours": temporal_res["min_train_val_gap_hours"],
            "block_assignments": temporal_res["block_assignments"],
            "s1_splits": s1_splits,
            "s2_all_splits": s2_splits,
            "s2_qc_tiers_full_roi": s2_qc_tiers_full_roi,
            "s2_qc_tiers_train_space": s2_qc_tiers_train_space,
            "s2_qc_tiers_val_space": s2_qc_tiers_val_space,
            "s2_qc_tiers_test_space": s2_qc_tiers_test_space,
            "s2_clear6_frac_train_space": s2_clear6_frac_train_space,
            "summary_metadata_all": temporal_res["summary"],
            "summary_usable": {
                "train": {
                    "n_s1": sum(1 for s in s1_splits if s == "train"),
                    "n_s2_usable": sum(1 for s, t in zip(s2_splits, s2_qc_tiers_train_space) if s == "train" and t != "exclude"),
                    "n_s2_clean": sum(1 for s, t in zip(s2_splits, s2_qc_tiers_train_space) if s == "train" and t == "clean"),
                },
                "val": {
                    "n_s1": sum(1 for s in s1_splits if s == "val"),
                    "n_s2_usable": sum(1 for s, t in zip(s2_splits, s2_qc_tiers_val_space) if s == "val" and t != "exclude"),
                    "n_s2_clean": sum(1 for s, t in zip(s2_splits, s2_qc_tiers_val_space) if s == "val" and t == "clean"),
                },
                "test": {
                    "n_s1": sum(1 for s in s1_splits if s == "test"),
                    "n_s2_usable": sum(1 for s, t in zip(s2_splits, s2_qc_tiers_test_space) if s == "test" and t != "exclude"),
                    "n_s2_clean": sum(1 for s, t in zip(s2_splits, s2_qc_tiers_test_space) if s == "test" and t == "clean"),
                },
            },
        },
        "tidal_lag": lag_res,
        "label_summaries": label_summaries,
        "donor_matching": donor_matching,
    }
    if reserve_s2_ref_eval and s2_ref_eval_info is not None:
        splits_and_coverage["s2_ref_eval"] = s2_ref_eval_info
    splits_json_path.write_text(
        json.dumps(splits_and_coverage, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ret_summary: Dict[str, Any] = {
        "schema_version": schema_version,
        "site": site_name,
        "out_site_dir": str(out_site_dir),
        "zarr_path": str(zarr_path),
        "qc_manifest_path": str(qc_json_path),
        "splits_and_coverage_path": str(splits_json_path),
        "train_stats_path": str(stats_npz_path),
        "tau_train_h": tau_train_h,
        "lag_identified": bool(lag_res["lag_identified"]),
        "n_s1": n_s1,
        "n_s2_total": n_s2_all,
        "n_s2_usable": n_s2_usable_full,
        "patch_counts": {k: len(v) for k, v in splits_and_coverage["spatial_split"]["patches"].items()},
    }
    if reserve_s2_ref_eval and s2_ref_eval_info is not None:
        ret_summary["s2_ref_eval"] = s2_ref_eval_info
    return ret_summary

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build multi-source Zarr datasets and manifests")
    parser.add_argument("--config", default="configs/dataset.yaml", help="Path to data YAML config")
    parser.add_argument("--sites", nargs="*", default=None, help="Optional subset of sites to build")
    parser.add_argument("--raw_dir", default=None, help="Optional override for raw GEE export directory")
    parser.add_argument("--processed_dir", default=None, help="Optional override for processed output directory")
    parser.add_argument("--fes_dir", default=None, help="Optional override for FES2022 directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output artifacts")
    args = parser.parse_args(argv)

    cfg = load_dataset_config(Path(args.config) if args.config else None)
    raw_dir = Path(args.raw_dir or cfg["paths"]["raw_dir"])
    processed_dir = Path(args.processed_dir or cfg["paths"]["processed_dir"])
    fes_dir = Path(args.fes_dir or cfg["paths"]["fes_dir"])
    sites = list(args.sites) if args.sites else list(cfg["sites"])

    write_s2_refl, reserve_s2_ref_eval, _ = _resolve_s2_ref_flags(cfg)
    if write_s2_refl or reserve_s2_ref_eval:
        _guard_not_legacy_processed_dir(processed_dir, is_site_dir=False)

    if not sites:
        print("[ERROR] No sites specified.")
        return 1

    shared_fes = FES2022Query(str(fes_dir))

    for sname in sites:
        summary = build_site_dataset(
            raw_site_dir=raw_dir / sname,
            site_name=sname,
            out_site_dir=processed_dir / sname,
            config=cfg,
            fes_dir=fes_dir,
            fes_query=shared_fes,
            overwrite=bool(args.overwrite),
        )
        print(
            f"[OK] {sname}: S1={summary['n_s1']}, S2_usable={summary['n_s2_usable']}/{summary['n_s2_total']}, "
            f"tau_train={summary['tau_train_h']:+.1f}h (identified={summary['lag_identified']}), "
            f"patches={summary['patch_counts']}"
        )

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
