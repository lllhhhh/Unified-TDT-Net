"""Quality-control validation for Google Earth Engine Sentinel-1/2 exports."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
from scipy import ndimage, stats

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SITE_COASTAL_REFS: Dict[str, Tuple[float, float]] = {
    "sundarbans_west": (88.90, 21.50),
    "gaoqiao_shankou": (109.68, 21.42),
    "maipo_futian": (113.92, 22.42),
}

SITE_UPLAND_DEM_MIN_M: Dict[str, float] = {
    "sundarbans_west": 3.0,
    "gaoqiao_shankou": 10.0,
    "maipo_futian": 10.0,
}
SITE_DEFAULT_EFF_LAG_H: Dict[str, float] = {
    "gaoqiao_shankou": 2.0,
    "maipo_futian": 2.5,
    "sundarbans_west": 1.75,
}

S1_NODATA_INT16 = -32768
DEM_NODATA_INT16 = -32768
DEM_SATURATED_MAX_INT16 = 32767
S2_REFL_BANDS = ("B2", "B3", "B4", "B8", "B11", "B12")
S2_BANDS_REQUIRED = ("B2", "B3", "B4", "B8", "B11", "B12", "SCL")

S2_HAZE_SEVERE_B2 = 0.085
S2_HAZE_MODERATE_B2 = 0.068
S2_WATER_SWIR_ANOMALY_B11 = 0.060
S2_MIN_CLEAR6_WARN = 0.85
S2_MIN_SCENE_CLEAR6_EXCLUDE = 0.10
S2_B2_ZERO_GAP_WARN_FRAC = 0.02
LAG_SWEEP_HOURS: Tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 2.5, 3.0)
_MIN_VALID_EPOCH_MS = 0.0
_MAX_VALID_EPOCH_MS = 4_102_444_800_000.0
_MIN_VALID_MJD = 40587.0
_MAX_VALID_MJD = 88069.0

def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def _band_name_map(src: rasterio.DatasetReader) -> Dict[str, int]:
    descs = src.descriptions
    mapping: Dict[str, int] = {}
    for i, d in enumerate(descs, start=1):
        if d:
            mapping[str(d).strip()] = i
    return mapping

def _check_grid_match(
    ref_meta: Tuple[str, Tuple[int, int], Tuple[float, ...]],
    src: rasterio.DatasetReader,
    label: str,
    issues: List[str],
) -> None:
    ref_crs, ref_shape, ref_tf = ref_meta
    cur_crs = str(src.crs)
    cur_shape = (int(src.height), int(src.width))
    cur_tf = tuple(round(v, 4) for v in src.transform[:6])
    if cur_crs != ref_crs:
        issues.append(f"[GRID] {label} CRS mismatch: {cur_crs} != {ref_crs}")
    if cur_shape != ref_shape:
        issues.append(f"[GRID] {label} shape mismatch: {cur_shape} != {ref_shape}")
    if cur_tf != ref_tf:
        issues.append(f"[GRID] {label} transform mismatch: {cur_tf} != {ref_tf}")

def _safe_corr(x: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < 5 or float(np.std(x[valid])) < 1e-9 or float(np.std(y[valid])) < 1e-9:
        return {"n": int(valid.sum()), "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    r, p = stats.pearsonr(x[valid], y[valid])
    rho, ps = stats.spearmanr(x[valid], y[valid])
    return {
        "n": int(valid.sum()),
        "pearson_r": round(float(r), 4),
        "pearson_p": round(float(p), 5),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(ps), 5),
    }

def _parse_scene_mjd(
    rows: Sequence[Dict[str, str]],
    label: str,
    issues: List[str],
) -> np.ndarray:
    from src.data.fes_query import is_strict_utc_iso, iso_to_mjd, ms_to_mjd

    mjds: List[float] = []
    for idx, r in enumerate(rows):
        ms_raw = (r.get("time_start_ms") or "").strip()
        iso_raw = (r.get("utc_iso") or "").strip()
        mjd_ms: Optional[float] = None
        mjd_iso: Optional[float] = None
        if ms_raw:
            try:
                ms_val = float(ms_raw)
                if np.isfinite(ms_val) and _MIN_VALID_EPOCH_MS <= ms_val <= _MAX_VALID_EPOCH_MS:
                    mjd_ms = float(ms_to_mjd(ms_val))
                else:
                    issues.append(f"[TIME] {label} row {idx} time_start_ms out of range or non-finite: {ms_raw}")
            except ValueError:
                issues.append(f"[TIME] {label} row {idx} time_start_ms unparseable: {ms_raw}")
        if iso_raw:
            if is_strict_utc_iso(iso_raw):
                cand_iso = float(iso_to_mjd([iso_raw])[0])
                if np.isfinite(cand_iso) and _MIN_VALID_MJD <= cand_iso <= _MAX_VALID_MJD:
                    mjd_iso = cand_iso
                else:
                    issues.append(f"[TIME] {label} row {idx} utc_iso out of valid year range (1970-2100): {iso_raw}")
            else:
                issues.append(f"[TIME] {label} row {idx} utc_iso missing exact time or invalid: {iso_raw}")
        if mjd_ms is not None and mjd_iso is not None:
            diff_sec = abs(mjd_ms - mjd_iso) * 86400.0
            if diff_sec > 2.0:
                issues.append(
                    f"[TIME] {label} row {idx} time_start_ms vs utc_iso mismatch {diff_sec:.2f}s (>2s)"
                )
            mjds.append(mjd_ms)
        elif mjd_ms is not None:
            mjds.append(mjd_ms)
        elif mjd_iso is not None:
            mjds.append(mjd_iso)
        else:
            issues.append(f"[TIME] {label} row {idx} missing valid UTC timestamp")
            mjds.append(float("nan"))
    return np.asarray(mjds, dtype=np.float64)

def _query_tides_strict(
    fes_query,
    lon: float,
    lat: float,
    mjd: np.ndarray,
    label: str,
    issues: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    tides, flags = fes_query.query_vectorized(
        np.array([lon], dtype=np.float64),
        np.array([lat], dtype=np.float64),
        mjd,
        mode="timeseries",
        fill_nan=False,
        return_flags=True,
        dtype=np.float64,
    )
    tides_1d = np.asarray(tides[0], dtype=np.float64)
    flags_1d = np.asarray(flags[0])
    nan_n = int(np.isnan(tides_1d).sum())
    if nan_n > 0:
        issues.append(f"[TIDE_NAN] {label} returned {nan_n}/{len(tides_1d)} NaN tides at offshore node ({lon}, {lat})")
    return tides_1d, flags_1d

def _summarize_tile_audit(site_dir: Path, site_name: str) -> Optional[Dict[str, object]]:
    audit_csv = site_dir / f"{site_name}_S2_existing_tile_audit.csv"
    if not audit_csv.exists():
        return None
    rows = _read_csv_rows(audit_csv)
    by_date: Dict[str, List[float]] = {}
    mgrs_set = set()
    for r in rows:
        d = (r.get("date_str") or "").strip()
        if r.get("mgrs_tile"):
            mgrs_set.add(r["mgrs_tile"].strip())
        if d and r.get("time_start_ms"):
            by_date.setdefault(d, []).append(float(r["time_start_ms"]))
    max_span_ms = 0.0
    for ts_list in by_date.values():
        if len(ts_list) >= 2:
            max_span_ms = max(max_span_ms, max(ts_list) - min(ts_list))
    return {
        "file": audit_csv.name,
        "n_tile_rows": len(rows),
        "n_dates": len(by_date),
        "mgrs_tiles": sorted(mgrs_set),
        "max_intra_day_time_span_ms": round(max_span_ms, 1),
    }

def _extract_row_date_and_sort_mjd(row: Dict[str, str], fallback_idx: int) -> Tuple[str, float]:
    from src.data.fes_query import is_strict_utc_iso, iso_to_mjd, mjd_to_datetime64, ms_to_mjd

    ms_val: Optional[float] = None
    ms_raw = (row.get("time_start_ms") or "").strip()
    if ms_raw:
        try:
            cand = float(ms_raw)
            if np.isfinite(cand) and _MIN_VALID_EPOCH_MS <= cand <= _MAX_VALID_EPOCH_MS:
                ms_val = cand
        except ValueError:
            pass

    iso_raw = (row.get("utc_iso") or "").strip()
    date_str = (row.get("date_str") or "").strip()

    sort_mjd: float = float("inf")
    utc_date_from_ts: Optional[str] = None
    if ms_val is not None:
        sort_mjd = float(ms_to_mjd(ms_val))
        utc_date_from_ts = str(mjd_to_datetime64(np.array([sort_mjd]))[0])[:10]
    elif iso_raw and is_strict_utc_iso(iso_raw):
        try:
            cand_iso = float(iso_to_mjd([iso_raw])[0])
            if np.isfinite(cand_iso) and _MIN_VALID_MJD <= cand_iso <= _MAX_VALID_MJD:
                sort_mjd = cand_iso
                utc_date_from_ts = str(mjd_to_datetime64(np.array([sort_mjd]))[0])[:10]
        except (ValueError, OverflowError):
            sort_mjd = float("inf")

    if utc_date_from_ts is not None:
        date_key = utc_date_from_ts
    elif date_str:
        date_key = date_str
    elif len(iso_raw) >= 10 and iso_raw[:4].isdigit():
        date_key = iso_raw[:10]
    else:
        date_key = f"__unknown_{fallback_idx}"

    if not np.isfinite(sort_mjd) and len(date_key) == 10 and date_key[:4].isdigit():
        try:
            sort_mjd = float(iso_to_mjd([date_key + "T00:00:00"])[0])
        except (ValueError, OverflowError):
            sort_mjd = float("inf")

    return date_key, sort_mjd

def _load_s2_catalog(
    site_dir: Path,
    site_name: str,
    s2_csv: Path,
    s2_tifs: List[Path],
    ref_meta: Tuple[str, Tuple[int, int], Tuple[float, ...]],
    issues: List[str],
    warnings: List[str],
) -> Tuple[List[Dict[str, object]], Dict[object, Tuple[rasterio.DatasetReader, Dict[str, int]]], int]:
    s2_open: Dict[object, Tuple[rasterio.DatasetReader, Dict[str, int]]] = {}
    batch_pattern = re.compile(rf"^{re.escape(site_name)}_S2_batch(\d+)$")
    try:
        for bp in s2_tifs:
            m = batch_pattern.match(bp.stem)
            if not m:
                warnings.append(f"[S2_FILE_SKIP] skipping non-standard batch filename: {bp.name}")
                continue
            bid = int(m.group(1))
            if bid in s2_open:
                warnings.append(f"[S2_BATCH_DUP] duplicate batch {bid} file {bp.name}; keeping first file")
                continue
            ds = rasterio.open(bp)
            _check_grid_match(ref_meta, ds, bp.name, issues)
            s2_open[bid] = (ds, _band_name_map(ds))

        primary_rows = sorted(_read_csv_rows(s2_csv), key=lambda r: int(float(r["scene_idx"])))
        merged: List[Dict[str, object]] = []
        seen_dates = set()
        for idx, r in enumerate(primary_rows):
            d, sort_mjd = _extract_row_date_and_sort_mjd(r, idx)
            if d in seen_dates:
                warnings.append(f"[S2_DUP] duplicate date {d} in metadata table; keeping first entry")
                continue
            seen_dates.add(d)
            merged.append({
                "row": r,
                "source": "batch",
                "raster_key": int(float(r["batch_id"])),
                "date_str": d,
                "sort_mjd": sort_mjd,
            })

        supp_tif = site_dir / f"{site_name}_S2_supp.tif"
        supp_csv = site_dir / f"{site_name}_S2_supp_meta.csv"
        n_supp_added = 0
        if supp_tif.exists() ^ supp_csv.exists():
            issues.append(
                f"[S2_SUPP_PAIR] incomplete supplemental files: tif={supp_tif.exists()}, csv={supp_csv.exists()}"
            )
        elif supp_tif.exists() and supp_csv.exists():
            ds_supp = rasterio.open(supp_tif)
            _check_grid_match(ref_meta, ds_supp, supp_tif.name, issues)
            s2_open["supp"] = (ds_supp, _band_name_map(ds_supp))
            supp_rows = sorted(_read_csv_rows(supp_csv), key=lambda r: int(float(r["scene_idx"])))
            for idx, r in enumerate(supp_rows):
                d, sort_mjd = _extract_row_date_and_sort_mjd(r, 10000 + idx)
                if d in seen_dates:
                    warnings.append(f"[S2_SUPP_DUP] supplemental date {d} duplicates primary batch; keeping primary")
                    continue
                seen_dates.add(d)
                merged.append({
                    "row": r,
                    "source": "supp",
                    "raster_key": "supp",
                    "date_str": d,
                    "sort_mjd": sort_mjd,
                })
                n_supp_added += 1

        merged.sort(key=lambda item: (float(item["sort_mjd"]), str(item["date_str"])))
        return merged, s2_open, n_supp_added
    except Exception:
        for ds, _ in s2_open.values():
            ds.close()
        raise

def _compute_cross_sensor_gaps(s1_mjd: np.ndarray, s2_mjd: np.ndarray) -> Dict[str, Optional[float]]:
    s1_v = s1_mjd[np.isfinite(s1_mjd)]
    s2_v = s2_mjd[np.isfinite(s2_mjd)]
    if s1_v.size == 0 or s2_v.size == 0:
        return {"same_day_pairs": 0, "min_gap_hours": None, "median_s2_to_nearest_s1_hours": None}
    diff_h = np.abs(s2_v[:, None] - s1_v[None, :]) * 24.0
    nearest_h = np.min(diff_h, axis=1)
    s1_days = set(np.floor(s1_v).astype(np.int64).tolist())
    same_day = sum(1 for d in np.floor(s2_v).astype(np.int64).tolist() if d in s1_days)
    return {
        "same_day_pairs": int(same_day),
        "min_gap_hours": round(float(nearest_h.min()), 2),
        "median_s2_to_nearest_s1_hours": round(float(np.median(nearest_h)), 2),
    }

def _find_peak_lag(
    series: np.ndarray,
    lag_tides: Dict[float, np.ndarray],
    expected_sign: int,
) -> Dict[str, object]:
    best_lag: Optional[float] = None
    best_score = 0.0
    best_corr: Optional[Dict[str, Optional[float]]] = None
    for lag_h, tides in lag_tides.items():
        c = _safe_corr(series, tides)
        r = c["pearson_r"]
        if r is None:
            continue
        score = r * expected_sign
        if score > best_score:
            best_score = score
            best_lag = lag_h
            best_corr = c
    return {"peak_lag_h": best_lag, "corr": best_corr}

def audit_site(
    site_dir: Path,
    site_name: str,
    fes_dir: Optional[Path] = None,
    stride: int = 2,
    fes_query=None,
) -> Dict[str, object]:
    issues: List[str] = []
    warnings: List[str] = []
    report: Dict[str, object] = {
        "audit_schema_version": "qc_v1",
        "site": site_name,
        "site_dir": str(site_dir),
        "stride": int(stride),
        "passed": False,
        "issues": issues,
        "warnings": warnings,
    }

    s1_tif = site_dir / f"{site_name}_S1_stack.tif"
    s1_csv = site_dir / f"{site_name}_S1_meta.csv"
    s2_csv = site_dir / f"{site_name}_S2_meta.csv"
    aux_tif = site_dir / f"{site_name}_Aux_10m.tif"
    s2_tifs = sorted(site_dir.glob(f"{site_name}_S2_batch*.tif"))

    for req_p in (s1_tif, s1_csv, s2_csv, aux_tif):
        if not req_p.exists():
            issues.append(f"[MISSING] missing required file: {req_p.name}")
    if not s2_tifs:
        issues.append(f"[MISSING] no S2 batch stack found: {site_name}_S2_batch*.tif")
    if issues:
        return report

    s1_rows = sorted(_read_csv_rows(s1_csv), key=lambda r: int(float(r["scene_idx"])))

    with rasterio.open(aux_tif) as src_aux:
        ref_meta = (
            str(src_aux.crs),
            (int(src_aux.height), int(src_aux.width)),
            tuple(round(v, 4) for v in src_aux.transform[:6]),
        )
        aux_bmap = _band_name_map(src_aux)
        for req_b in ("worldcover_2021", "murray_tidal_flat", "jrc_water_occ", "cop_dem_cm"):
            if req_b not in aux_bmap:
                issues.append(f"[AUX] missing band description: {req_b} (found: {list(aux_bmap.keys())})")
        if issues:
            return report

        wc_full = src_aux.read(aux_bmap["worldcover_2021"])
        murray_full = src_aux.read(aux_bmap["murray_tidal_flat"])
        jrc_full = src_aux.read(aux_bmap["jrc_water_occ"])
        dem_raw_full = src_aux.read(aux_bmap["cop_dem_cm"])

    report["grid"] = {
        "crs": ref_meta[0],
        "height_px": ref_meta[1][0],
        "width_px": ref_meta[1][1],
        "transform": list(ref_meta[2]),
    }

    dem_sat_max_px_full = int((dem_raw_full == DEM_SATURATED_MAX_INT16).sum())
    mg_full = wc_full == 95
    water_full = wc_full == 80
    high_conf_water_full = water_full & (jrc_full >= 95)
    dem_valid_full = dem_raw_full != DEM_NODATA_INT16
    dem_m_full = np.where(dem_valid_full, dem_raw_full.astype(np.float32) * 0.01, np.nan)
    upland_dem_min = SITE_UPLAND_DEM_MIN_M.get(site_name, 10.0)
    upland_tree_full = (wc_full == 10) & dem_valid_full & (dem_m_full >= upland_dem_min)
    if int(upland_tree_full.sum()) < 50:
        upland_tree_full = (wc_full == 10) & dem_valid_full
    tidal_flat_full = (murray_full == 1) & (~mg_full)
    murray_non_wc80_full = tidal_flat_full & (~water_full)
    if dem_sat_max_px_full > 0:
        warnings.append(
            f"[AUX_DEM_CAP] cop_dem_cm has {dem_sat_max_px_full} pixels capped at int16 max 327.67 m (upland relief only)"
        )

    wc = wc_full[::stride, ::stride]
    murray = murray_full[::stride, ::stride]
    jrc = jrc_full[::stride, ::stride]
    dem_raw = dem_raw_full[::stride, ::stride]

    dem_valid = dem_raw != DEM_NODATA_INT16

    min_stat_samples = max(5, int(np.ceil(20.0 / (stride * stride))))

    mg_mask = wc == 95
    water_mask = wc == 80
    high_conf_water = water_mask & (jrc >= 95)
    tidal_flat_mask = (murray == 1) & (~mg_mask)
    murray_non_wc80 = tidal_flat_mask & (~water_mask)

    er_px = max(1, int(round(3 / stride)))
    mg_core = ndimage.binary_erosion(mg_mask, iterations=er_px) if mg_mask.any() else np.zeros_like(mg_mask)
    mg_edge = mg_mask & (~mg_core)

    report["landcover_summary"] = {
        "mangrove_frac": round(float(mg_full.mean()), 4),
        "permanent_water_frac": round(float(water_full.mean()), 4),
        "high_conf_water_frac": round(float((water_full & (jrc_full >= 95)).mean()), 4),
        "land_non_mangrove_frac": round(float(np.isin(wc_full, [10, 20, 30, 40, 50, 60]).mean()), 4),
        "murray_tidal_flat_frac": round(float(tidal_flat_full.mean()), 4),
        "murray_tidal_flat_px": int(tidal_flat_full.sum()),
        "murray_non_wc80_px": int(murray_non_wc80_full.sum()),
        "jrc_intermittent_water_10_90_frac": round(float(((jrc_full >= 10) & (jrc_full <= 90)).mean()), 4),
        "dem_valid_frac": round(float((dem_raw_full != DEM_NODATA_INT16).mean()), 4),
        "dem_saturated_max_px": dem_sat_max_px_full,
    }
    if float(np.isin(wc_full, [10, 20, 30, 40, 50, 60]).mean()) < 0.05:
        warnings.append("[SCENE] non-mangrove terrestrial share < 5%")
    if int(tidal_flat_full.sum()) < 500 or int(murray_non_wc80_full.sum()) < 50:
        warnings.append(
            f"[AUX_MURRAY] sparse Murray tidal flat coverage (non-mangrove={int(tidal_flat_full.sum())} px, non-WC80={int(murray_non_wc80_full.sum())} px); insufficient standalone tidal-flat basis"
        )

    s1_valid_fracs: List[float] = []
    s1_water_valid_fracs: List[float] = []
    s1_hc_water_valid_fracs: List[float] = []
    s1_mg_vv_means: List[float] = []
    s1_mg_vh_means: List[float] = []
    s1_mg_pol_px_fracs: List[float] = []
    s1_core_vv: List[float] = []
    s1_core_vh: List[float] = []
    s1_edge_vv: List[float] = []
    s1_flat_vv: List[float] = []
    s1_water_vv: List[float] = []
    s1_pol_swap_scenes: List[str] = []
    s1_low_valid_scenes: List[str] = []
    always_nodata_mask = np.ones(wc.shape, dtype=bool)
    vv_min_obs = float("inf")
    vv_max_obs = float("-inf")

    s1_shape_ok = False
    with rasterio.open(s1_tif) as src_s1:
        _check_grid_match(ref_meta, src_s1, s1_tif.name, issues)
        s1_shape_ok = (int(src_s1.height), int(src_s1.width)) == ref_meta[1]
        s1_bmap = _band_name_map(src_s1)
        if s1_shape_ok:
            for row in s1_rows:
                b_vv = row["band_vv"].strip()
                b_vh = row["band_vh"].strip()
                if b_vv not in s1_bmap or b_vh not in s1_bmap:
                    issues.append(f"[S1] missing bands {b_vv}/{b_vh} (only {len(s1_bmap)} named bands found)")
                    break
                vv_raw = src_s1.read(s1_bmap[b_vv])[::stride, ::stride]
                vh_raw = src_s1.read(s1_bmap[b_vh])[::stride, ::stride]
                valid = (vv_raw != S1_NODATA_INT16) & (vh_raw != S1_NODATA_INT16)
                always_nodata_mask &= ~valid

                vv = np.where(valid, vv_raw.astype(np.float32) * 0.01, np.nan)
                vh = np.where(valid, vh_raw.astype(np.float32) * 0.01, np.nan)
                if valid.any():
                    vv_min_obs = min(vv_min_obs, float(np.nanmin(vv)))
                    vv_max_obs = max(vv_max_obs, float(np.nanmax(vv)))

                vfrac = float(valid.mean())
                s1_valid_fracs.append(vfrac)
                if vfrac < 0.98:
                    s1_low_valid_scenes.append(f"{b_vv}({row.get('utc_iso', '')[:10]}):{vfrac:.4f}")

                if water_mask.any():
                    s1_water_valid_fracs.append(float(valid[water_mask].mean()))
                    if (water_mask & valid).any():
                        s1_water_vv.append(float(np.nanmean(vv[water_mask & valid])))
                if high_conf_water.any():
                    s1_hc_water_valid_fracs.append(float(valid[high_conf_water].mean()))

                if mg_mask.any() and (mg_mask & valid).any():
                    mg_v = mg_mask & valid
                    mg_vv_m = float(np.nanmean(vv[mg_v]))
                    mg_vh_m = float(np.nanmean(vh[mg_v]))
                    s1_mg_vv_means.append(mg_vv_m)
                    s1_mg_vh_means.append(mg_vh_m)
                    s1_mg_pol_px_fracs.append(float(np.mean(vv[mg_v] > vh[mg_v])))
                    if mg_vv_m <= mg_vh_m:
                        s1_pol_swap_scenes.append(
                            f"{b_vv}({row.get('utc_iso', '')[:10]}):VV={mg_vv_m:.2f}<=VH={mg_vh_m:.2f}"
                        )

                s1_core_vv.append(float(np.nanmean(vv[mg_core])) if (mg_core & valid).sum() >= min_stat_samples else np.nan)
                s1_core_vh.append(float(np.nanmean(vh[mg_core])) if (mg_core & valid).sum() >= min_stat_samples else np.nan)
                s1_edge_vv.append(float(np.nanmean(vv[mg_edge])) if (mg_edge & valid).sum() >= min_stat_samples else np.nan)
                s1_flat_vv.append(float(np.nanmean(vv[tidal_flat_mask])) if (tidal_flat_mask & valid).sum() >= min_stat_samples else np.nan)

    mean_s1_valid = float(np.mean(s1_valid_fracs)) if s1_valid_fracs else 0.0
    min_s1_valid = float(np.min(s1_valid_fracs)) if s1_valid_fracs else 0.0
    mean_water_valid = float(np.mean(s1_water_valid_fracs)) if s1_water_valid_fracs else 0.0
    min_water_valid = float(np.min(s1_water_valid_fracs)) if s1_water_valid_fracs else 0.0
    min_hc_water_valid = float(np.min(s1_hc_water_valid_fracs)) if s1_hc_water_valid_fracs else 0.0
    mean_mg_vv = float(np.nanmean(s1_mg_vv_means)) if s1_mg_vv_means else float("nan")
    mean_mg_vh = float(np.nanmean(s1_mg_vh_means)) if s1_mg_vh_means else float("nan")
    always_nodata_px = int(always_nodata_mask.sum()) if s1_valid_fracs else int(wc.size)

    if s1_shape_ok:
        if min_s1_valid < 0.90:
            issues.append(f"[S1_LEAK] minimum S1 scene valid fraction too low ({min_s1_valid:.2%}, mean {mean_s1_valid:.2%})")
        if water_mask.any() and min_water_valid < 0.90:
            issues.append(f"[S1_WATER_MASKED] minimum S1 valid fraction over permanent water is {min_water_valid:.2%} (possible sea-mask artifact)")
        if high_conf_water.any() and min_hc_water_valid < 0.90:
            issues.append(f"[S1_HC_WATER_MASKED] minimum S1 valid fraction over high-confidence permanent water is {min_hc_water_valid:.2%}")
        if s1_pol_swap_scenes:
            issues.append(f"[S1_POL_SWAP] {len(s1_pol_swap_scenes)} scenes have mangrove VV <= VH: {s1_pol_swap_scenes[:3]}")
        if s1_low_valid_scenes:
            warnings.append(f"[S1_EDGE_GAP] {len(s1_low_valid_scenes)} S1 scenes have valid fraction < 98%: {s1_low_valid_scenes[:4]}")
        if always_nodata_px > 0:
            warnings.append(
                f"[S1_STATIC_NODATA] {always_nodata_px} sampled pixels ({always_nodata_px / max(int(wc.size), 1):.2%}) are persistently missing across all {len(s1_rows)} S1 scenes"
            )

    report["s1_audit"] = {
        "n_scenes": len(s1_rows),
        "orbit_passes": sorted({r.get("orbit_pass", "") for r in s1_rows}),
        "rel_orbits": sorted({r.get("rel_orbit", "") for r in s1_rows}),
        "mean_valid_frac": round(mean_s1_valid, 4),
        "min_scene_valid_frac": round(min_s1_valid, 4),
        "water_valid_frac": round(mean_water_valid, 4),
        "min_scene_water_valid_frac": round(min_water_valid, 4),
        "min_scene_high_conf_water_valid_frac": round(min_hc_water_valid, 4),
        "always_nodata_sampled_px": always_nodata_px,
        "always_nodata_frac": round(float(always_nodata_px / max(int(wc.size), 1)), 5),
        "vv_range_db": [round(vv_min_obs, 2), round(vv_max_obs, 2)] if np.isfinite(vv_min_obs) else None,
        "water_mean_vv_db": round(float(np.nanmean(s1_water_vv)), 2) if s1_water_vv else None,
        "mangrove_mean_vv_db": round(mean_mg_vv, 2) if np.isfinite(mean_mg_vv) else None,
        "mangrove_mean_vh_db": round(mean_mg_vh, 2) if np.isfinite(mean_mg_vh) else None,
        "min_scene_mg_vv_gt_vh_px_frac": round(float(np.min(s1_mg_pol_px_fracs)), 4) if s1_mg_pol_px_fracs else None,
        "n_pol_swap_scenes": len(s1_pol_swap_scenes),
    }

    s2_open: Dict[object, Tuple[rasterio.DatasetReader, Dict[str, int]]] = {}
    s2_merged_rows: List[Dict[str, str]] = []
    s2_scene_qc: List[Dict[str, object]] = []
    s2_edge_mndwi: List[float] = []
    s2_flat_mndwi: List[float] = []
    s2_flat_water_frac: List[float] = []
    s2_non_wc80_flat_water_frac: List[float] = []

    try:
        merged_entries, s2_open, n_supp_added = _load_s2_catalog(
            site_dir, site_name, s2_csv, s2_tifs, ref_meta, issues, warnings
        )
        s2_merged_rows = [e["row"] for e in merged_entries]

        s2_clear6_fracs: List[float] = []
        s2_legacy_clear_fracs: List[float] = []
        water_obs_all = np.zeros(wc.shape, dtype=np.int16)
        clear_obs_all = np.zeros(wc.shape, dtype=np.int16)
        water_obs_clean = np.zeros(wc.shape, dtype=np.int16)
        clear_obs_clean = np.zeros(wc.shape, dtype=np.int16)

        for entry in merged_entries:
            row = entry["row"]
            rkey = entry["raster_key"]
            prefix = row["band_prefix"].strip()
            if rkey not in s2_open:
                issues.append(f"[S2] missing stack key={rkey}")
                break
            ds, bmap = s2_open[rkey]
            if (int(ds.height), int(ds.width)) != ref_meta[1]:
                continue
            missing_b = [f"{prefix}_{b}" for b in S2_BANDS_REQUIRED if f"{prefix}_{b}" not in bmap]
            if missing_b:
                issues.append(f"[S2] {rkey} missing bands: {missing_b[:4]}")
                break

            b2_full = ds.read(bmap[f"{prefix}_B2"])
            b3_full = ds.read(bmap[f"{prefix}_B3"])
            b4_full = ds.read(bmap[f"{prefix}_B4"])
            b8_full = ds.read(bmap[f"{prefix}_B8"])
            b11_full = ds.read(bmap[f"{prefix}_B11"])
            b12_full = ds.read(bmap[f"{prefix}_B12"])
            scl_full = ds.read(bmap[f"{prefix}_SCL"])

            scl_clear_full = np.isin(scl_full, [4, 5, 6, 7])
            all6_pos_full = (
                (b2_full > 0) & (b3_full > 0) & (b4_full > 0)
                & (b8_full > 0) & (b11_full > 0) & (b12_full > 0)
            )
            clear6_full = scl_clear_full & all6_pos_full
            legacy_clear_full = scl_clear_full & (b3_full > 0) & (b8_full > 0)
            b2_zero_in_scl = int((scl_clear_full & (b2_full <= 0)).sum())
            b2_zero_frac = float(b2_zero_in_scl / max(int(wc_full.size), 1))

            clear6_frac = float(clear6_full.mean())
            legacy_clear_frac = float(legacy_clear_full.mean())
            s2_clear6_fracs.append(clear6_frac)
            s2_legacy_clear_fracs.append(legacy_clear_frac)

            up_m = upland_tree_full & clear6_full
            dw_m = high_conf_water_full & clear6_full
            upland_b2_med = float(np.median(b2_full[up_m]) * 0.0001) if int(up_m.sum()) >= 20 else None
            deep_water_b11_med = float(np.median(b11_full[dw_m]) * 0.0001) if int(dw_m.sum()) >= 20 else None

            b3 = b3_full[::stride, ::stride].astype(np.float32) * 0.0001
            b4 = b4_full[::stride, ::stride].astype(np.float32) * 0.0001
            b8 = b8_full[::stride, ::stride].astype(np.float32) * 0.0001
            b11 = b11_full[::stride, ::stride].astype(np.float32) * 0.0001
            clear6 = clear6_full[::stride, ::stride]

            mndwi = (b3 - b11) / (b3 + b11 + 1e-6)
            ndvi = (b8 - b4) / (b8 + b4 + 1e-6)

            mg_c = mg_mask & clear6
            mg_mndwi_med = float(np.median(mndwi[mg_c])) if int(mg_c.sum()) >= min_stat_samples else None
            mg_ndvi_med = float(np.median(ndvi[mg_c])) if int(mg_c.sum()) >= min_stat_samples else None

            qc_flags: List[str] = []
            if clear6_frac < S2_MIN_SCENE_CLEAR6_EXCLUDE:
                qc_flags.append("near_zero_clear6")
            if upland_b2_med is not None and upland_b2_med >= S2_HAZE_SEVERE_B2:
                qc_flags.append("haze_severe")
            elif upland_b2_med is not None and upland_b2_med >= S2_HAZE_MODERATE_B2:
                qc_flags.append("haze_moderate")
            if deep_water_b11_med is not None and deep_water_b11_med >= S2_WATER_SWIR_ANOMALY_B11:
                qc_flags.append("water_swir_anomaly")
            if b2_zero_frac >= S2_B2_ZERO_GAP_WARN_FRAC:
                qc_flags.append("b2_zero_gap")
            if S2_MIN_SCENE_CLEAR6_EXCLUDE <= clear6_frac < S2_MIN_CLEAR6_WARN:
                qc_flags.append("low_clear6")

            if any(f in qc_flags for f in ("near_zero_clear6", "haze_severe", "water_swir_anomaly")):
                qc_tier = "exclude"
            elif qc_flags:
                qc_tier = "warn"
            else:
                qc_tier = "clean"

            s2_scene_qc.append({
                "date_str": entry["date_str"],
                "source": entry["source"],
                "band_prefix": prefix,
                "time_start_ms": row.get("time_start_ms"),
                "utc_iso": row.get("utc_iso"),
                "clear6_frac": round(clear6_frac, 4),
                "b3b8_clear_frac": round(legacy_clear_frac, 4),
                "b2_zero_in_scl_clear_px": b2_zero_in_scl,
                "b2_zero_in_scl_clear_frac": round(b2_zero_frac, 4),
                "upland_b2_med": round(upland_b2_med, 4) if upland_b2_med is not None else None,
                "deep_water_b11_med": round(deep_water_b11_med, 4) if deep_water_b11_med is not None else None,
                "mg_mndwi_med": round(mg_mndwi_med, 4) if mg_mndwi_med is not None else None,
                "mg_ndvi_med": round(mg_ndvi_med, 4) if mg_ndvi_med is not None else None,
                "qc_flags": qc_flags,
                "qc_tier": qc_tier,
            })

            clear_obs_all += clear6.astype(np.int16)
            water_obs_all += (clear6 & (mndwi > 0.0)).astype(np.int16)
            if qc_tier != "exclude":
                clear_obs_clean += clear6.astype(np.int16)
                water_obs_clean += (clear6 & (mndwi > 0.0)).astype(np.int16)

            s2_edge_mndwi.append(
                float(np.nanmean(mndwi[mg_edge & clear6])) if (mg_edge & clear6).sum() >= min_stat_samples else np.nan
            )
            s2_flat_mndwi.append(
                float(np.nanmean(mndwi[tidal_flat_mask & clear6])) if (tidal_flat_mask & clear6).sum() >= min_stat_samples else np.nan
            )
            s2_flat_water_frac.append(
                float(np.mean(mndwi[tidal_flat_mask & clear6] > 0.0)) if (tidal_flat_mask & clear6).sum() >= min_stat_samples else np.nan
            )
            s2_non_wc80_flat_water_frac.append(
                float(np.mean(mndwi[murray_non_wc80 & clear6] > 0.0)) if (murray_non_wc80 & clear6).sum() >= min_stat_samples else np.nan
            )

        n_total_s2 = len(s2_scene_qc)
        n_exclude_s2 = sum(1 for x in s2_scene_qc if x["qc_tier"] == "exclude")
        n_warn_s2 = sum(1 for x in s2_scene_qc if x["qc_tier"] == "warn")
        n_usable_s2 = n_total_s2 - n_exclude_s2
        mean_clear6 = float(np.mean(s2_clear6_fracs)) if s2_clear6_fracs else 0.0

        if not issues:
            if n_usable_s2 == 0:
                issues.append(f"[S2_NO_USABLE] all {n_total_s2} S2 scenes excluded by QC; zero usable scenes")
            elif mean_clear6 < 0.50:
                issues.append(f"[S2_LOW_CLEAR6] mean 6-band S2 clear fraction too low ({mean_clear6:.2%} < 50%)")

        min_obs_all = max(3, n_total_s2 // 2)
        wf_all = np.divide(water_obs_all, np.maximum(clear_obs_all, 1))
        dyn_all = (clear_obs_all >= min_obs_all) & (wf_all >= 0.1) & (wf_all <= 0.9)

        min_obs_clean = max(3, n_usable_s2 // 2)
        wf_clean = np.divide(water_obs_clean, np.maximum(clear_obs_clean, 1))
        dyn_clean = (clear_obs_clean >= min_obs_clean) & (wf_clean >= 0.1) & (wf_clean <= 0.9)

        if n_exclude_s2 > 0:
            ex_list = [f"{x['band_prefix']}({x['date_str']}:{','.join(x['qc_flags'])})" for x in s2_scene_qc if x["qc_tier"] == "exclude"]
            warnings.append(f"[S2_QC_EXCLUDE] {n_exclude_s2} scenes flagged for haze/SWIR/empty anomaly (excluded): {ex_list}")
        if n_warn_s2 > 0:
            w_list = [f"{x['band_prefix']}({x['date_str']}:{','.join(x['qc_flags'])})" for x in s2_scene_qc if x["qc_tier"] == "warn"]
            warnings.append(f"[S2_QC_WARN] {n_warn_s2} scenes have light haze or partial gaps (per-pixel 6-band mask required): {w_list}")

        tile_audit_summary = _summarize_tile_audit(site_dir, site_name)
        n_valid_batches = sum(1 for k in s2_open if isinstance(k, int))
        report["s2_audit"] = {
            "clear_mask_definition": "SCL in {4,5,6,7} and all 6 reflectance bands (B2,B3,B4,B8,B11,B12) > 0",
            "n_scenes": n_total_s2,
            "n_batches": n_valid_batches,
            "n_supp_scenes": n_supp_added,
            "n_qc_clean": n_total_s2 - n_exclude_s2 - n_warn_s2,
            "n_qc_warn": n_warn_s2,
            "n_qc_exclude": n_exclude_s2,
            "n_usable_non_exclude": n_usable_s2,
            "mean_clear_frac": round(mean_clear6, 4),
            "min_clear6_frac": round(float(np.min(s2_clear6_fracs)), 4) if s2_clear6_fracs else 0.0,
            "mean_b3b8_clear_frac": round(float(np.mean(s2_legacy_clear_fracs)), 4) if s2_legacy_clear_fracs else 0.0,
            "dynamic_inundation_zone_10_90_frac": round(float(dyn_all.mean()), 4),
            "clean_dynamic_inundation_zone_10_90_frac": round(float(dyn_clean.mean()), 4),
            "clean_dyn_zone_wc95_roi_frac": round(float((dyn_clean & mg_mask).mean()), 4),
            "clean_dyn_zone_wc80_roi_frac": round(float((dyn_clean & water_mask).mean()), 4),
            "clean_dyn_zone_wc50_roi_frac": round(float((dyn_clean & (wc == 50)).mean()), 4),
            "clean_dyn_zone_wc40_roi_frac": round(float((dyn_clean & (wc == 40)).mean()), 4),
            "existing_tile_audit": tile_audit_summary,
            "scene_qc": s2_scene_qc,
        }
    finally:
        for ds, _ in s2_open.values():
            ds.close()

    if not issues:
        s1_mjd = _parse_scene_mjd(s1_rows, f"{site_name}_S1", issues)
        s2_mjd = _parse_scene_mjd(s2_merged_rows, f"{site_name}_S2", issues)
        cross_gaps = _compute_cross_sensor_gaps(s1_mjd, s2_mjd)

        q = fes_query
        if q is None and fes_dir is not None and (fes_dir / "ocean_tide.yaml").exists():
            from src.data.fes_query import FES2022Query
            q = FES2022Query(str(fes_dir))

        if q is not None and site_name in SITE_COASTAL_REFS and not issues:
            from src.data.fes_query import datetime64_to_mjd

            ref_lon, ref_lat = SITE_COASTAL_REFS[site_name]
            eff_lag_h = SITE_DEFAULT_EFF_LAG_H.get(site_name, 2.0)

            s1_tides_0, s1_flags = _query_tides_strict(q, ref_lon, ref_lat, s1_mjd, f"{site_name}_S1", issues)
            s2_tides_0, s2_flags = _query_tides_strict(q, ref_lon, ref_lat, s2_mjd, f"{site_name}_S2", issues)
            all_flag_arrays: List[np.ndarray] = [s1_flags, s2_flags]

            hourly_dt = np.arange(
                np.datetime64("2022-01-01T00:00:00", "s"),
                np.datetime64("2024-01-01T00:00:00", "s"),
                np.timedelta64(1, "h"),
            )
            h_all, h_all_flags = _query_tides_strict(
                q, ref_lon, ref_lat, datetime64_to_mjd(hourly_dt), f"{site_name}_hourly", issues
            )
            all_flag_arrays.append(h_all_flags)
            if np.isfinite(h_all).any():
                p10_m, p90_m = [float(v) for v in np.nanpercentile(h_all, [10, 90])]
            else:
                p10_m, p90_m = float("nan"), float("nan")

            s1_lag_tides: Dict[float, np.ndarray] = {}
            s2_lag_tides: Dict[float, np.ndarray] = {}
            for lag_h in LAG_SWEEP_HOURS:
                if lag_h == 0.0:
                    s1_lag_tides[lag_h] = s1_tides_0
                    s2_lag_tides[lag_h] = s2_tides_0
                else:
                    t1_l, f1_l = _query_tides_strict(
                        q, ref_lon, ref_lat, s1_mjd - lag_h / 24.0, f"{site_name}_S1_lag{lag_h}", issues
                    )
                    t2_l, f2_l = _query_tides_strict(
                        q, ref_lon, ref_lat, s2_mjd - lag_h / 24.0, f"{site_name}_S2_lag{lag_h}", issues
                    )
                    s1_lag_tides[lag_h] = t1_l
                    s2_lag_tides[lag_h] = t2_l
                    all_flag_arrays.extend([f1_l, f2_l])

            if eff_lag_h in s2_lag_tides:
                s2_tides_eff = s2_lag_tides[eff_lag_h]
            else:
                s2_tides_eff, f2_eff = _query_tides_strict(
                    q, ref_lon, ref_lat, s2_mjd - eff_lag_h / 24.0, f"{site_name}_S2_efflag", issues
                )
                all_flag_arrays.append(f2_eff)

            all_flags_cat = np.concatenate([f.ravel() for f in all_flag_arrays])
            extrap_cnt = int(np.sum(all_flags_cat < 0))
            if extrap_cnt > 0:
                warnings.append(
                    f"[TIDE_EXTRAPOLATED] offshore node ({ref_lon}, {ref_lat}) hit {extrap_cnt}/{all_flags_cat.size} extrapolated pyFES flags; verify offshore node lies outside nearshore extrapolation"
                )

            usable_mask = np.array([x["qc_tier"] != "exclude" for x in s2_scene_qc], dtype=bool)
            s2_usable_0 = s2_tides_0[usable_mask]
            s2_usable_eff = s2_tides_eff[usable_mask]

            s2_p10_cnt_0 = int(np.sum(s2_usable_0 <= p10_m)) if np.isfinite(p10_m) else 0
            s2_p90_cnt_0 = int(np.sum(s2_usable_0 >= p90_m)) if np.isfinite(p90_m) else 0
            s2_p10_cnt_eff = int(np.sum(s2_usable_eff <= p10_m)) if np.isfinite(p10_m) else 0
            s2_p90_cnt_eff = int(np.sum(s2_usable_eff >= p90_m)) if np.isfinite(p90_m) else 0

            if np.isfinite(p10_m) and (s2_p10_cnt_0 == 0 or s2_p10_cnt_eff <= 1):
                warnings.append(
                    f"[TIDE_TAIL_LOW] few usable S2 scenes at <=P10 ({p10_m:+.3f}m) low tide (lag0={s2_p10_cnt_0}, eff={s2_p10_cnt_eff})"
                )
            if np.isfinite(p90_m) and (s2_p90_cnt_0 <= 1 or s2_p90_cnt_eff <= 1):
                warnings.append(
                    f"[TIDE_TAIL_HIGH] few usable S2 scenes at >=P90 ({p90_m:+.3f}m) high tide (lag0={s2_p90_cnt_0}, eff={s2_p90_cnt_eff})"
                )

            s2_lag_tides_usable = {lh: arr[usable_mask] for lh, arr in s2_lag_tides.items()}
            arr_s2_edge_mndwi = np.asarray(s2_edge_mndwi, dtype=np.float64)[usable_mask]
            arr_s2_flat_mndwi = np.asarray(s2_flat_mndwi, dtype=np.float64)[usable_mask]
            arr_s2_flat_wf = np.asarray(s2_flat_water_frac, dtype=np.float64)[usable_mask]
            arr_s2_non_wc80_wf = np.asarray(s2_non_wc80_flat_water_frac, dtype=np.float64)[usable_mask]

            arr_s1_edge_vv = np.asarray(s1_edge_vv, dtype=np.float64)
            arr_s1_flat_vv = np.asarray(s1_flat_vv, dtype=np.float64)
            arr_s1_core_vv = np.asarray(s1_core_vv, dtype=np.float64)
            arr_s1_core_vh = np.asarray(s1_core_vh, dtype=np.float64)

            s1_finite = s1_tides_0[np.isfinite(s1_tides_0)]
            s2_finite = s2_usable_0[np.isfinite(s2_usable_0)]
            s2_all_finite = s2_tides_0[np.isfinite(s2_tides_0)]

            report["tide_physics_probe"] = {
                "coastal_ref_lonlat": [ref_lon, ref_lat],
                "all_hours_2022_2023_p10_p90_m": [round(p10_m, 3), round(p90_m, 3)]
                if (np.isfinite(p10_m) and np.isfinite(p90_m)) else None,
                "eff_lag_ref_h": eff_lag_h,
                "s1_tide_range_m": [round(float(s1_finite.min()), 3), round(float(s1_finite.max()), 3)]
                if s1_finite.size else None,
                "s1_tide_std_m": round(float(s1_finite.std()), 3) if s1_finite.size else None,
                "s1_p10_p90_counts_lag0": [int(np.sum(s1_finite <= p10_m)), int(np.sum(s1_finite >= p90_m))]
                if (s1_finite.size and np.isfinite(p10_m)) else [0, 0],
                "s2_tide_range_m": [round(float(s2_all_finite.min()), 3), round(float(s2_all_finite.max()), 3)]
                if s2_all_finite.size else None,
                "s2_tide_std_m": round(float(s2_all_finite.std()), 3) if s2_all_finite.size else None,
                "s2_usable_tide_range_m": [round(float(s2_finite.min()), 3), round(float(s2_finite.max()), 3)]
                if s2_finite.size else None,
                "s2_usable_tide_std_m": round(float(s2_finite.std()), 3) if s2_finite.size else None,
                "s2_usable_p10_p90_counts_lag0": [s2_p10_cnt_0, s2_p90_cnt_0],
                "s2_usable_p10_p90_counts_efflag": [s2_p10_cnt_eff, s2_p90_cnt_eff],
                "fes_quality_flags_unique": sorted({int(v) for v in all_flags_cat.tolist()}),
                "fes_extrapolated_query_count": extrap_cnt,
                "cross_sensor_timing_gap": cross_gaps,
                "s1_edge_vv_vs_tide": _safe_corr(arr_s1_edge_vv, s1_tides_0),
                "s1_tidal_flat_vv_vs_tide": _safe_corr(arr_s1_flat_vv, s1_tides_0),
                "s1_core_vv_vs_tide": _safe_corr(arr_s1_core_vv, s1_tides_0),
                "s1_core_vh_vs_tide": _safe_corr(arr_s1_core_vh, s1_tides_0),
                "s2_edge_mndwi_vs_tide": _safe_corr(arr_s2_edge_mndwi, s2_usable_0),
                "s2_tidal_flat_mndwi_vs_tide": _safe_corr(arr_s2_flat_mndwi, s2_usable_0),
                "s2_tidal_flat_water_frac_vs_tide": _safe_corr(arr_s2_flat_wf, s2_usable_0),
                "s2_murray_non_wc80_water_frac_vs_tide": _safe_corr(arr_s2_non_wc80_wf, s2_usable_0),
                "peak_lag_probe": {
                    "s1_edge_vv": _find_peak_lag(arr_s1_edge_vv, s1_lag_tides, expected_sign=-1),
                    "s1_tidal_flat_vv": _find_peak_lag(arr_s1_flat_vv, s1_lag_tides, expected_sign=-1),
                    "s2_edge_mndwi": _find_peak_lag(arr_s2_edge_mndwi, s2_lag_tides_usable, expected_sign=+1),
                    "s2_tidal_flat_water_frac": _find_peak_lag(arr_s2_flat_wf, s2_lag_tides_usable, expected_sign=+1),
                    "s2_murray_non_wc80_water_frac": _find_peak_lag(arr_s2_non_wc80_wf, s2_lag_tides_usable, expected_sign=+1),
                },
            }

    report["passed"] = len(issues) == 0
    return report

def main() -> int:
    parser = argparse.ArgumentParser(description="Ingestion quality control for exported Sentinel-1/2 stacks")
    parser.add_argument("--raw_dir", default="data/gee_raw", help="Root directory containing per-site exported stacks")
    parser.add_argument("--site", default=None, help="Inspect only the specified study site")
    parser.add_argument("--fes_dir", default="data/fes2022", help="Local FES2022b tide model directory (leave empty to skip tide probes)")
    parser.add_argument("--stride", type=int, default=2, help="Spatial subsampling stride (default 2; use 1 for full resolution)")
    parser.add_argument("--out_json", default=None, help="Optional JSON path for saving the structured QC report")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    if not raw_dir.exists():
        print(f"[ERROR] Directory not found: {raw_dir}")
        return 1

    sites = [args.site] if args.site else sorted([p.name for p in raw_dir.iterdir() if p.is_dir()])
    if not sites:
        print(f"[ERROR] {raw_dir} contains no study-site subdirectories")
        return 1

    fes_dir = Path(args.fes_dir) if args.fes_dir else None
    shared_fes = None
    if fes_dir is not None and (fes_dir / "ocean_tide.yaml").exists():
        from src.data.fes_query import FES2022Query
        shared_fes = FES2022Query(str(fes_dir))

    all_reports = []
    all_passed = True

    for sname in sites:
        rep = audit_site(
            raw_dir / sname,
            sname,
            fes_dir=fes_dir,
            stride=max(1, args.stride),
            fes_query=shared_fes,
        )
        all_reports.append(rep)
        all_passed = all_passed and bool(rep["passed"])

        status = "PASS" if rep["passed"] else "FAIL"
        print(f"\n================ [{status}] {sname} ================")
        if "grid" in rep:
            g = rep["grid"]
            print(f"  Grid: {g['crs']} | {g['height_px']} x {g['width_px']} px (stride={rep['stride']})")
        if "s1_audit" in rep:
            s1 = rep["s1_audit"]
            pol_px_str = (
                f"{s1['min_scene_mg_vv_gt_vh_px_frac']:.1%}"
                if s1["min_scene_mg_vv_gt_vh_px_frac"] is not None else "N/A"
            )
            print(
                f"  S1 ({s1['n_scenes']} scenes, orbits {s1['orbit_passes']}/{s1['rel_orbits']}): "
                f"min scene valid {s1['min_scene_valid_frac']:.2%}, min high-conf water valid {s1['min_scene_high_conf_water_valid_frac']:.2%}, "
                f"water VV={s1['water_mean_vv_db']} dB, mangrove VV={s1['mangrove_mean_vv_db']} / VH={s1['mangrove_mean_vh_db']} dB "
                f"(min per-pixel VV>VH {pol_px_str})"
            )
        if "s2_audit" in rep:
            s2 = rep["s2_audit"]
            print(
                f"  S2 ({s2['n_scenes']} scenes = {s2['n_batches']} batches + {s2['n_supp_scenes']} supplement | "
                f"clean={s2['n_qc_clean']}, warn={s2['n_qc_warn']}, exclude={s2['n_qc_exclude']}): "
                f"6-band clear mean {s2['mean_clear_frac']:.1%} (min {s2['min_clear6_frac']:.1%}), "
                f"clean dynamic inundation zone {s2['clean_dynamic_inundation_zone_10_90_frac']:.2%} "
                f"(WC95={s2['clean_dyn_zone_wc95_roi_frac']:.2%}, WC50={s2['clean_dyn_zone_wc50_roi_frac']:.2%})"
            )
        if "tide_physics_probe" in rep:
            tp = rep["tide_physics_probe"]
            pk = tp["peak_lag_probe"]
            print(
                f"  FES2022 ({tp['coastal_ref_lonlat']}): P10/P90={tp['all_hours_2022_2023_p10_p90_m']} m | "
                f"usable S2 tails <=P10/>=P90: lag0={tp['s2_usable_p10_p90_counts_lag0']}, eff(+{tp['eff_lag_ref_h']}h)={tp['s2_usable_p10_p90_counts_efflag']}"
            )
            print(f"    cross-sensor timing gap: {tp['cross_sensor_timing_gap']}")
            print(f"    S1 fringe VV vs tide:  lag0={tp['s1_edge_vv_vs_tide']['pearson_r']} | peak={pk['s1_edge_vv']}")
            print(f"    S1 tidal-flat VV vs tide:  lag0={tp['s1_tidal_flat_vv_vs_tide']['pearson_r']} | peak={pk['s1_tidal_flat_vv']}")
            print(f"    S2 fringe MNDWI vs tide: lag0={tp['s2_edge_mndwi_vs_tide']['pearson_r']} | peak={pk['s2_edge_mndwi']}")
            print(f"    S2 tidal-flat water% vs tide:  lag0={tp['s2_tidal_flat_water_frac_vs_tide']['pearson_r']} | peak={pk['s2_tidal_flat_water_frac']}")
        for w in rep["warnings"]:
            print(f"  [WARN] {w}")
        for err in rep["issues"]:
            print(f"  [FAIL] {err}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nQC report written to: {out_p}")

    return 0 if all_passed else 2

if __name__ == "__main__":
    raise SystemExit(main())
