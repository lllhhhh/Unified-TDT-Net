"""Synthetic site fixtures and data-isolation unit tests."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
import torch
import zarr

from src.data.build_dataset import build_site_dataset, load_dataset_config, main as build_main
from src.data.inspect_gee_exports import S1_NODATA_INT16, S2_BANDS_REQUIRED
from src.data.dataset import (
    TidalInundationDataset,
    compute_pooled_train_stats,
    create_tidal_dataloader,
    load_site_train_stats,
)
from src.data.labels import (
    IGNORE_INDEX,
    assign_temporal_blocks_metadata_only,
    build_spatial_strip_masks,
    compute_coastal_connectivity,
    compute_five_class_labels,
    decode_s1_db_and_valid,
    extract_split_patches,
    fit_train_only_tidal_lag,
    match_s1_to_s2_donors,
    select_static_strip_axis,
    verify_cross_split_buffer,
)

class _MockFES:

    def __init__(self, amplitude_m: float = 1.2, phase_offset_h: float = 0.0, period_days: float = 0.5175):
        self.amplitude_m = float(amplitude_m)
        self.phase_offset_h = float(phase_offset_h)
        self.period_days = float(period_days)

    def eval_mjd(self, mjd: np.ndarray) -> np.ndarray:
        t = np.asarray(mjd, dtype=np.float64) - self.phase_offset_h / 24.0
        return self.amplitude_m * np.sin(2.0 * np.pi * (t - 59580.0) / self.period_days)

    def query_vectorized(
        self,
        lons,
        lats,
        mjd,
        mode: str = "auto",
        fill_nan: bool = True,
        return_flags: bool = False,
        dtype=np.float32,
    ):
        vals = self.eval_mjd(mjd)
        out = np.tile(vals[None, :], (len(lons), 1)).astype(dtype)
        flags = np.ones_like(out, dtype=np.int8)
        return (out, flags) if return_flags else out

def _write_tif(
    path: Path,
    bands: List[Tuple[str, np.ndarray]],
    dtype: str,
    nodata: int,
    crs: str = "EPSG:32650",
) -> None:
    h, w = bands[0][1].shape
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": len(bands),
        "dtype": dtype,
        "crs": crs,
        "transform": from_origin(188150.0, 2496870.0, 10.0, 10.0),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        for i, (name, arr) in enumerate(bands, start=1):
            dst.write(arr.astype(dtype), i)
            dst.set_band_description(i, name)

def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def _create_synthetic_site(
    site_dir: Path,
    site_name: str = "maipo_futian",
    *,
    height: int = 760,
    width: int = 144,
    n_s1: int = 18,
    n_s2: int = 18,
    true_lag_h: float = 1.5,
    s1_vv_offset_db: float = 0.0,
    fes: Optional[_MockFES] = None,
    include_cloud_and_warn: bool = True,
    tamper_space_mask: Optional[np.ndarray] = None,
    tamper_s1_time_indices: Optional[set] = None,
    tamper_s2_time_indices: Optional[set] = None,
    tamper_qc_flip_s2_indices: Optional[set] = None,
    low_db_probe_coord: Optional[Tuple[int, int]] = None,
    nodata_s1_coord: Optional[Tuple[int, int]] = None,
    unmatched_s1_idx: Optional[int] = None,
) -> Dict[str, Any]:
    site_dir.mkdir(parents=True, exist_ok=True)
    mock_fes = fes if fes is not None else _MockFES()

    wc = np.full((height, width), 10, dtype=np.int16)
    wc[:, 0:32] = 80
    wc[:, 32:60] = 60
    wc[:, 60:100] = 95
    wc[:, 100:120] = 10
    wc[20 : height - 20, 120:130] = 80
    wc[:, 130:width] = 10

    murray = np.zeros((height, width), dtype=np.int16)
    murray[:, 32:60] = 1

    jrc = np.zeros((height, width), dtype=np.int16)
    jrc[:, 0:32] = 100
    jrc[:, 32:60] = 45
    jrc[20 : height - 20, 120:130] = 95

    dem = np.full((height, width), 2000, dtype=np.int16)
    dem[:, 0:32] = 0
    dem[:, 32:60] = 100
    dem[:, 60:80] = 200
    dem[:, 80:100] = 400
    dem[20 : height - 20, 120:130] = 1500

    _write_tif(
        site_dir / f"{site_name}_Aux_10m.tif",
        [
            ("worldcover_2021", wc),
            ("murray_tidal_flat", murray),
            ("jrc_water_occ", jrc),
            ("cop_dem_cm", dem),
        ],
        dtype="int16",
        nodata=-32768,
    )

    base_ms = 1641000000000
    s1_bands: List[Tuple[str, np.ndarray]] = []
    s1_rows: List[Dict[str, object]] = []
    s1_mjds = []

    for i in range(n_s1):
        offset_ms = (i * 10 * 86400 + ((i * 3) % 12) * 3600) * 1000
        if unmatched_s1_idx is not None and i == int(unmatched_s1_idx):
            offset_ms += 600 * 86400 * 1000
        ts_ms = base_ms + offset_ms
        mjd = 40587.0 + ts_ms / 86_400_000.0
        s1_mjds.append(mjd)
        h_true = float(mock_fes.eval_mjd(np.array([mjd - true_lag_h / 24.0]))[0])

        vv_db = np.full((height, width), -10.5 + s1_vv_offset_db, dtype=np.float32)
        vh_db = np.full((height, width), -16.5 + s1_vv_offset_db, dtype=np.float32)
        vv_db[:, 0:32] = -21.0 + s1_vv_offset_db
        vh_db[:, 0:32] = -27.0 + s1_vv_offset_db
        flat_vv = -13.0 - 4.0 * np.clip(h_true, -1.2, 1.2) + s1_vv_offset_db
        vv_db[:, 32:60] = flat_vv
        vh_db[:, 32:60] = flat_vv - 6.0
        vv_db[:, 60:100] = -8.5 + s1_vv_offset_db
        vh_db[:, 60:100] = -14.5 + s1_vv_offset_db

        if low_db_probe_coord is not None:
            pr, pc = low_db_probe_coord
            vv_db[pr, pc] = -36.5
            vh_db[pr, pc] = -42.0

        if tamper_space_mask is not None:
            vv_db[tamper_space_mask] += 4.25
            vh_db[tamper_space_mask] += 3.75
        if tamper_s1_time_indices is not None and i in tamper_s1_time_indices:
            vv_db[:, :] += 5.5
            vh_db[:, :] += 4.5

        vv_i16 = np.round(vv_db * 100.0).astype(np.int16)
        vh_i16 = np.round(vh_db * 100.0).astype(np.int16)
        if nodata_s1_coord is not None:
            nr, nc = nodata_s1_coord
            vv_i16[nr, nc] = S1_NODATA_INT16
        b_vv = f"s1_{i:02d}_VV"
        b_vh = f"s1_{i:02d}_VH"
        s1_bands.extend([(b_vv, vv_i16), (b_vh, vh_i16)])
        iso = str(np.datetime64(ts_ms, "ms")).split(".")[0]
        s1_rows.append({
            "scene_idx": i,
            "utc_iso": iso,
            "time_start_ms": str(float(ts_ms)),
            "orbit_pass": "ASCENDING",
            "rel_orbit": "11.0",
            "band_vv": b_vv,
            "band_vh": b_vh,
        })

    _write_tif(site_dir / f"{site_name}_S1_stack.tif", s1_bands, dtype="int16", nodata=S1_NODATA_INT16)
    _write_csv(
        site_dir / f"{site_name}_S1_meta.csv",
        ["scene_idx", "utc_iso", "time_start_ms", "orbit_pass", "rel_orbit", "band_vv", "band_vh"],
        s1_rows,
    )

    s2_bands: List[Tuple[str, np.ndarray]] = []
    s2_rows: List[Dict[str, object]] = []
    for j in range(n_s2):
        offset_ms = (j * 10 * 86400 + 86400 + ((j * 3) % 12) * 3600) * 1000
        ts_ms = base_ms + offset_ms
        mjd = 40587.0 + ts_ms / 86_400_000.0
        h_true = float(mock_fes.eval_mjd(np.array([mjd - true_lag_h / 24.0]))[0])

        b2 = np.full((height, width), 350, dtype=np.uint16)
        b3 = np.full((height, width), 550, dtype=np.uint16)
        b4 = np.full((height, width), 350, dtype=np.uint16)
        b8 = np.full((height, width), 2800, dtype=np.uint16)
        b11 = np.full((height, width), 1500, dtype=np.uint16)
        b12 = np.full((height, width), 900, dtype=np.uint16)
        scl = np.full((height, width), 4, dtype=np.uint16)

        b3[:, 0:32] = 600
        b8[:, 0:32] = 200
        b11[:, 0:32] = 120
        scl[:, 0:32] = 6

        b3[20 : height - 20, 120:130] = 600
        b8[20 : height - 20, 120:130] = 200
        b11[20 : height - 20, 120:130] = 130
        scl[20 : height - 20, 120:130] = 6

        b4[:, 32:60] = 500
        b8[:, 32:60] = 650
        flood_frac = float(np.clip((h_true + 1.2) / 2.4, 0.0, 1.0))
        n_flood_cols = int(round(flood_frac * 28))
        if n_flood_cols > 0:
            c_end = 32 + n_flood_cols
            b3[:, 32:c_end] = 620
            b11[:, 32:c_end] = 150
            scl[:, 32:c_end] = 6
        if n_flood_cols < 28:
            c_start = 32 + n_flood_cols
            b3[:, c_start:60] = 500
            b11[:, c_start:60] = 1400
            scl[:, c_start:60] = 5

        if h_true > 0.1:
            b3[:, 60:80] = 620
            b11[:, 60:80] = 160
            scl[:, 60:80] = 6

        if include_cloud_and_warn and j % 3 == 0:
            scl[10:20, 40:50] = 9
        if include_cloud_and_warn and j == 2:
            b2[:, 100:120] = 720
            b2[:, 130:width] = 720

        if tamper_space_mask is not None:
            b3[tamper_space_mask] = 700
            b11[tamper_space_mask] = 140
            b8[tamper_space_mask] = 3500
            b4[tamper_space_mask] = 250
            if tamper_qc_flip_s2_indices is not None and j in tamper_qc_flip_s2_indices:
                scl[tamper_space_mask] = 9
        if tamper_s2_time_indices is not None and j in tamper_s2_time_indices:
            b2[:, 100:120] = 1100
            b2[:, 130:width] = 1100
            scl[:, :] = 9
            b3[:, 32:100] = 720
            b11[:, 32:100] = 140
            b8[:, 32:100] = 4000
            b4[:, 32:100] = 200

        pref = f"s2_{j:02d}"
        arrs = {"B2": b2, "B3": b3, "B4": b4, "B8": b8, "B11": b11, "B12": b12, "SCL": scl}
        for bname in S2_BANDS_REQUIRED:
            s2_bands.append((f"{pref}_{bname}", arrs[bname]))

        iso = str(np.datetime64(ts_ms, "ms")).split(".")[0]
        s2_rows.append({
            "scene_idx": j,
            "date_str": iso[:10],
            "utc_iso": iso,
            "time_start_ms": str(float(ts_ms)),
            "batch_id": 0,
            "band_prefix": pref,
        })

    _write_tif(site_dir / f"{site_name}_S2_batch0.tif", s2_bands, dtype="uint16", nodata=0)
    _write_csv(
        site_dir / f"{site_name}_S2_meta.csv",
        ["scene_idx", "date_str", "utc_iso", "time_start_ms", "batch_id", "band_prefix"],
        s2_rows,
    )
    return {"wc": wc, "murray": murray, "jrc": jrc, "dem": dem}

def test_static_strip_axis_and_cross_split_buffer_assertion() -> None:
    mg_tall = np.zeros((200, 200), dtype=bool)
    mg_tall[10:190, 90:110] = True
    assert select_static_strip_axis(mg_tall) == "row"

    mg_wide = np.zeros((200, 200), dtype=bool)
    mg_wide[90:110, 10:190] = True
    assert select_static_strip_axis(mg_wide) == "col"

    res = build_spatial_strip_masks(height=800, width=256, axis="row", buffer_px=16)
    assert res["safe_masks"]["train"][0, :].all()
    assert res["safe_masks"]["train"][-1, :].all()

    patches = extract_split_patches(res["safe_masks"], patch_size=128, stride_train=64, stride_eval=128)
    assert len(patches["train"]) > 0
    assert len(patches["val"]) > 0
    assert len(patches["test"]) > 0

    gap_report = verify_cross_split_buffer(patches, patch_size=128, min_buffer_px=16)
    assert gap_report["min_gap_px"] is not None
    assert gap_report["min_gap_px"] >= 16

    bad_patches = {
        "train": [(0, 0)],
        "val": [(128 + 15, 0)],
        "test": [(500, 0)],
    }
    with pytest.raises(AssertionError, match="Cross-split buffer violation"):
        verify_cross_split_buffer(bad_patches, patch_size=128, min_buffer_px=16)

    exact_patches = {
        "train": [(0, 0)],
        "val": [(128 + 16, 0)],
        "test": [(500, 0)],
    }
    ok_report = verify_cross_split_buffer(exact_patches, patch_size=128, min_buffer_px=16)
    assert ok_report["train_vs_val"] == 16

def test_coastal_seed_rejects_interior_lake_and_low_jrc_border_pond() -> None:
    h, w = 260, 260
    wc = np.full((h, w), 10, dtype=np.int16)
    murray = np.zeros((h, w), dtype=np.int16)
    jrc = np.zeros((h, w), dtype=np.int16)
    dem = np.full((h, w), 1500, dtype=np.int16)

    wc[:, 0:50] = 80
    jrc[:, 0:50] = 95
    dem[:, 0:50] = 0

    wc[30:135, 110:215] = 80
    jrc[30:135, 110:215] = 98
    dem[30:135, 110:215] = 200

    wc[200:220, 245:260] = 80
    jrc[200:220, 245:260] = 25
    dem[200:220, 245:260] = 100

    out = compute_coastal_connectivity(wc, murray, jrc, dem, seed_min_px=10000, seed_min_jrc_mean=60.0)
    audit = out["seed_audit"]

    assert len(audit["selected_seeds"]) == 1
    assert audit["selected_seeds"][0]["size_px"] == 260 * 50
    assert audit["used_fallback"] is False
    assert len(audit["rejected_interior_big"]) == 1
    assert audit["rejected_interior_big"][0]["size_px"] == 105 * 105
    assert audit["rejected_interior_big"][0]["connected_px_in_coastal_conn"] == 0
    assert audit["rejected_interior_connected_total_px"] == 0
    assert len(audit["rejected_border_small"]) == 1
    assert audit["rejected_border_small"][0]["size_px"] == 20 * 15
    assert audit["rejected_border_small"][0]["connected_px_in_coastal_conn"] == 0

    jrc_bridge = jrc.copy()
    dem_bridge = dem.copy()
    jrc_bridge[80:90, 50:110] = 15
    dem_bridge[80:90, 50:110] = 200
    out_br = compute_coastal_connectivity(wc, murray, jrc_bridge, dem_bridge, seed_min_px=10000, seed_min_jrc_mean=60.0)
    assert out_br["seed_audit"]["rejected_interior_big"][0]["connected_px_in_coastal_conn"] == 105 * 105
    assert out_br["seed_audit"]["rejected_interior_connected_total_px"] == 105 * 105

    assert not out["coastal_seed"][50, 150]
    assert not out["coastal_conn"][50, 150]
    assert not out["coastal_seed"][210, 255]
    assert not out["coastal_conn"][210, 255]
    assert out["coastal_seed"][100, 10]
    assert out["coastal_conn"][100, 10]
    assert float(out["dist_to_water_m"][100, 10]) == 0.0
    assert float(out["dist_to_water_m"][100, 60]) == pytest.approx(110.0, abs=1e-3)

    wc2 = np.full((h, w), 10, dtype=np.int16)
    jrc2 = np.zeros((h, w), dtype=np.int16)
    wc2[0:20, 0:50] = 80
    jrc2[0:20, 0:50] = 70
    wc2[60:165, 80:185] = 80
    jrc2[60:165, 80:185] = 99
    out_fb = compute_coastal_connectivity(wc2, murray, jrc2, dem, seed_min_px=10000, seed_min_jrc_mean=60.0)
    assert out_fb["seed_audit"]["used_fallback"] is True
    assert len(out_fb["seed_audit"]["selected_seeds"]) == 1
    assert out_fb["seed_audit"]["selected_seeds"][0]["size_px"] == 1000
    assert not out_fb["coastal_seed"][100, 120]

def test_five_class_labels_mutual_exclusivity_and_ignore_255() -> None:
    n_scenes = 15
    c_cnt = np.array([[12, 12, 12, 12, 12, 12, 12, 12, 12, 4]], dtype=np.int16)
    w_cnt = np.array([[12, 4, 3, 0, 0, 1, 10, 4, 1, 4]], dtype=np.int16)
    ndvi_mean_target = np.array([[0.0, 0.15, 0.65, 0.70, 0.60, 0.65, 0.0, 0.55, 0.10, 0.10]], dtype=np.float32)
    ndvi_sum = ndvi_mean_target * c_cnt.astype(np.float32)

    wc = np.array([[80, 60, 95, 95, 10, 95, 80, 90, 60, 60]], dtype=np.int16)
    murray = np.array([[0, 1, 0, 0, 0, 0, 0, 0, 0, 1]], dtype=np.int16)
    coastal_conn = np.array([[True, True, True, True, False, True, False, True, True, True]], dtype=bool)

    res = compute_five_class_labels(c_cnt, w_cnt, ndvi_sum, n_scenes, wc, murray, coastal_conn)
    z = res["zone"][0].tolist()
    assert z == [0, 1, 2, 3, 4, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]

    hv = res["hydro_obs_valid"][0].tolist()
    assert hv[0:5] == [True, True, True, True, True]
    assert hv[6] is False
    assert hv[9] is False

    bd = res["ignore_breakdown"]
    assert bd["total_ignore_px"] == 5
    assert bd["low_clear_obs"] == 1
    assert bd["inland_water_or_pond"] == 1
    assert bd["single_water_obs"] == 2
    assert bd["vegetated_saltmarsh"] == 1
    assert bd["other_ambiguous"] == 0
    assert (
        bd["low_clear_obs"]
        + bd["inland_water_or_pond"]
        + bd["single_water_obs"]
        + bd["vegetated_saltmarsh"]
        + bd["other_ambiguous"]
        == bd["total_ignore_px"]
    )

def test_s1_sentinel_decoding_preserves_low_backscatter() -> None:
    raw = np.array(
        [
            [[-3650, -4200], [-1250, S1_NODATA_INT16]],
            [[-4100, -4200], [-1850, -2100]],
        ],
        dtype=np.int16,
    )
    db, valid = decode_s1_db_and_valid(raw, sentinel=-32768, scale=0.01, reduce_channel_axis=0)
    assert valid.shape == (2, 2)
    assert bool(valid[0, 0]) is True
    assert bool(valid[0, 1]) is True
    assert bool(valid[1, 0]) is True
    assert bool(valid[1, 1]) is False

    assert float(db[0, 0, 0]) == pytest.approx(-36.5, abs=1e-5)
    assert float(db[0, 0, 1]) == pytest.approx(-42.0, abs=1e-5)
    assert float(db[1, 0, 1]) == pytest.approx(-42.0, abs=1e-5)
    assert np.isnan(db[0, 1, 1]) and np.isnan(db[1, 1, 1])

def test_s1_s2_donor_matching_rules_and_zero_donor_flag() -> None:
    s1_mjd = np.array([60000.0, 60010.0, 60020.0, 60030.0, 60040.0], dtype=np.float64)
    s1_h = np.array([0.50, 0.50, 0.50, 0.50, 1.50], dtype=np.float64)
    s1_dh = np.array([0.30, 0.03, -0.30, 0.25, 0.20], dtype=np.float64)
    s1_ids = [f"s1_{i}" for i in range(5)]

    s2_mjd = np.array([60001.0, 60011.0, 60450.0, 60031.0], dtype=np.float64)
    s2_h = np.array([0.55, 0.45, 0.50, 0.50], dtype=np.float64)
    s2_dh = np.array([0.25, -0.04, -0.25, -0.30], dtype=np.float64)
    s2_ids = [f"s2_{j}" for j in range(4)]
    s2_tiers = ["clean", "warn", "clean", "clean"]

    res_usable = match_s1_to_s2_donors(
        s1_mjd, s1_h, s1_dh, s1_ids, s2_mjd, s2_h, s2_dh, s2_ids, s2_tiers, s2_qc_filter="usable"
    )
    assert res_usable["proxy_evaluable"] is True
    assert res_usable["n_matched"] == 4
    assert res_usable["n_unique_donors"] == 3
    assert res_usable["donor_reuse_counts"] == {"s2_0": 2, "s2_1": 1, "s2_3": 1}
    assert res_usable["rejection_breakdown"]["no_candidate_within_dh"] == 1
    assert res_usable["s1_tide_coverage"]["n_valid"] == 5
    assert res_usable["matched_s1_tide_coverage"]["n_valid"] == 4
    m = res_usable["matches"]
    assert m[0]["matched"] is True and m[0]["donor_scene_id"] == "s2_0"
    expected_w0 = np.exp(-0.05 / 0.15) * np.exp(-1.0 / 365.0)
    assert m[0]["weight"] == pytest.approx(expected_w0, abs=1e-5)
    assert m[1]["matched"] is True and m[1]["donor_scene_id"] == "s2_1"
    assert m[2]["matched"] is True and m[2]["donor_scene_id"] == "s2_3"
    assert m[3]["matched"] is True and m[3]["donor_scene_id"] == "s2_0"
    assert m[4]["matched"] is False and m[4]["weight"] == 0.0
    assert m[4]["reject_reason"] == "no_candidate_within_dh"

    res_clean = match_s1_to_s2_donors(
        s1_mjd, s1_h, s1_dh, s1_ids, s2_mjd, s2_h, s2_dh, s2_ids, s2_tiers, s2_qc_filter="clean_only"
    )
    assert res_clean["matches"][1]["matched"] is False
    assert res_clean["matches"][1]["weight"] == 0.0
    assert res_clean["matches"][1]["reject_reason"] == "blocked_by_phase"
    assert res_clean["n_unique_donors"] == 2

    res_one = match_s1_to_s2_donors(
        s1_mjd[:1], s1_h[:1], s1_dh[:1], s1_ids[:1],
        s2_mjd, s2_h, s2_dh, s2_ids, s2_tiers, s2_qc_filter="usable",
    )
    assert res_one["n_matched"] == 1 and res_one["n_unique_donors"] == 1
    assert res_one["proxy_evaluable"] is False

    res_zero = match_s1_to_s2_donors(
        s1_mjd[:2], np.array([2.5, 2.8]), s1_dh[:2], s1_ids[:2],
        s2_mjd, s2_h, s2_dh, s2_ids, s2_tiers, s2_qc_filter="usable",
    )
    assert res_zero["n_matched"] == 0
    assert res_zero["n_unique_donors"] == 0
    assert res_zero["proxy_evaluable"] is False
    assert all((not r["matched"]) and r["weight"] == 0.0 for r in res_zero["matches"])

def test_zero_leakage_perturbation_regression_bit_exact(tmp_path: Path) -> None:
    fes = _MockFES(amplitude_m=1.2)
    cfg = load_dataset_config()
    cfg["coastal_conn"]["seed_min_px"] = 10000
    cfg["audit"]["stride"] = 1

    raw_a = tmp_path / "raw_a" / "maipo_futian"
    out_a = tmp_path / "proc_a" / "maipo_futian"
    _create_synthetic_site(
        raw_a, "maipo_futian", fes=fes, true_lag_h=1.5, low_db_probe_coord=(10, 10)
    )
    summary_a = build_site_dataset(
        raw_a, "maipo_futian", out_a, config=cfg, fes_query=fes, overwrite=True
    )

    za = zarr.open_group(str(out_a / "maipo_futian.zarr"), mode="r")
    sp_a = json.loads((out_a / "splits_and_coverage.json").read_text(encoding="utf-8"))
    raw_split_map = np.asarray(za["static"]["spatial_split_raw"][:])
    val_test_space = (raw_split_map == 1) | (raw_split_map == 2)
    val_test_s1_idx = {i for i, s in enumerate(sp_a["temporal_split"]["s1_splits"]) if s in ("val", "test")}
    val_test_s2_idx = {i for i, s in enumerate(sp_a["temporal_split"]["s2_all_splits"]) if s in ("val", "test")}
    train_clean_s2_idx = [
        i for i, (s, qt) in enumerate(
            zip(sp_a["temporal_split"]["s2_all_splits"], sp_a["temporal_split"]["s2_qc_tiers_full_roi"])
        )
        if s == "train" and qt == "clean"
    ]
    assert len(val_test_s1_idx) > 0 and len(val_test_s2_idx) > 0 and len(train_clean_s2_idx) > 0
    qc_flip_idx = set(train_clean_s2_idx)

    raw_b = tmp_path / "raw_b" / "maipo_futian"
    out_b = tmp_path / "proc_b" / "maipo_futian"
    _create_synthetic_site(
        raw_b,
        "maipo_futian",
        fes=fes,
        true_lag_h=1.5,
        low_db_probe_coord=(10, 10),
        tamper_space_mask=val_test_space,
        tamper_s1_time_indices=val_test_s1_idx,
        tamper_s2_time_indices=val_test_s2_idx,
        tamper_qc_flip_s2_indices=qc_flip_idx,
    )
    summary_b = build_site_dataset(
        raw_b, "maipo_futian", out_b, config=cfg, fes_query=fes, overwrite=True
    )

    sp_b = json.loads((out_b / "splits_and_coverage.json").read_text(encoding="utf-8"))
    qc_b = json.loads((out_b / "qc_manifest.json").read_text(encoding="utf-8"))
    assert any(str(x).startswith("[S2_LOW_CLEAR6]") for x in qc_b["audit_issues"])
    fi0 = train_clean_s2_idx[0]
    assert sp_a["temporal_split"]["s2_qc_tiers_full_roi"][fi0] == "clean"
    assert sp_b["temporal_split"]["s2_qc_tiers_full_roi"][fi0] == "warn"
    assert sp_b["temporal_split"]["s2_qc_tiers_train_space"][fi0] == "clean"

    assert summary_a["tau_train_h"] == summary_b["tau_train_h"]
    assert summary_a["lag_identified"] is True and summary_b["lag_identified"] is True
    assert summary_a["tau_train_h"] == pytest.approx(1.5, abs=1e-6)

    with np.load(out_a / "train_stats.npz") as sa, np.load(out_b / "train_stats.npz") as sb:
        assert set(sa.files) == set(sb.files)
        for k in sa.files:
            assert np.array_equal(sa[k], sb[k]), f"Leakage detected in train_stats.npz[{k!r}]!"

    zb = zarr.open_group(str(out_b / "maipo_futian.zarr"), mode="r")
    for lbl_tag in ("train", "train_clean"):
        for arr_name in ("zone", "zone_valid", "hydro_obs", "hydro_obs_valid", "hydro_n_clear"):
            assert np.array_equal(za["labels"][lbl_tag][arr_name][:], zb["labels"][lbl_tag][arr_name][:]), (
                f"Leakage detected in labels/{lbl_tag}/{arr_name}!"
            )

    assert sp_a["donor_matching"]["effective"]["usable"]["train"] == sp_b["donor_matching"]["effective"]["usable"]["train"]
    assert sp_a["donor_matching"]["effective"]["clean_only"]["train"] == sp_b["donor_matching"]["effective"]["clean_only"]["train"]

    for qc_f in ("usable", "clean_only"):
        for mode in ("single_frame", "mono_pair"):
            with pytest.warns(UserWarning, match="static_canopy_prior"):
                ds_a = TidalInundationDataset(
                    tmp_path / "proc_a", "maipo_futian", split="train", mode=mode,
                    s2_qc_filter=qc_f, include_static_canopy_prior=True, allow_optical_prior_ablation=True,
                )
            with pytest.warns(UserWarning, match="static_canopy_prior"):
                ds_b = TidalInundationDataset(
                    tmp_path / "proc_b", "maipo_futian", split="train", mode=mode,
                    s2_qc_filter=qc_f, include_static_canopy_prior=True, allow_optical_prior_ablation=True,
                )
            assert len(ds_a) == len(ds_b) and len(ds_a) > 0
            for idx in range(len(ds_a)):
                item_a, item_b = ds_a[idx], ds_b[idx]
                assert item_a["meta"] == item_b["meta"]
                for k, v_a in item_a.items():
                    if k == "meta":
                        continue
                    assert torch.equal(v_a, item_b[k]), f"Bit mismatch in train sample[{idx}][{k!r}] (mode={mode}, qc={qc_f})!"

    bad_raw = tmp_path / "raw_missing" / "maipo_futian"
    bad_raw.mkdir(parents=True, exist_ok=True)
    with pytest.raises(RuntimeError, match="ingestion QC structural audit failed"):
        build_site_dataset(bad_raw, "maipo_futian", out_b, config=cfg, fes_query=fes, overwrite=True)
    assert (out_b / "maipo_futian.zarr").exists()
    assert (out_b / "train_stats.npz").exists()

    class _NaNFES(_MockFES):
        def query_vectorized(self, lons, lats, mjd, mode="auto", fill_nan=True, return_flags=False, dtype=np.float32):
            out = np.full((len(lons), len(mjd)), np.nan, dtype=dtype)
            flags = np.full_like(out, -1, dtype=np.int8)
            return (out, flags) if return_flags else out

    with pytest.raises(RuntimeError, match=r"\[TIDE_NAN\]"):
        build_site_dataset(raw_b, "maipo_futian", out_b, config=cfg, fes_query=_NaNFES(), overwrite=True)
    assert (out_b / "maipo_futian.zarr").exists()
    assert (out_b / "train_stats.npz").exists()

    cfg_no_qc = copy.deepcopy(cfg)
    cfg_no_qc["audit"]["require_pass"] = False
    with pytest.raises(RuntimeError, match=r"\[TIDE_NAN\]"):
        build_site_dataset(raw_b, "maipo_futian", out_b, config=cfg_no_qc, fes_query=_NaNFES(), overwrite=True)
    assert (out_b / "maipo_futian.zarr").exists()
    assert (out_b / "train_stats.npz").exists()

    assert not np.array_equal(za["labels"]["val_static"]["zone"][:], zb["labels"]["val_static"]["zone"][:])

def test_loso_test_blocks_target_stats_and_uses_offshore_tide(tmp_path: Path) -> None:
    fes = _MockFES(amplitude_m=1.2)
    cfg = load_dataset_config()
    cfg["coastal_conn"]["seed_min_px"] = 10000
    proc_root = tmp_path / "processed"

    _create_synthetic_site(
        tmp_path / "raw" / "gaoqiao_shankou", "gaoqiao_shankou", fes=fes, true_lag_h=1.0, s1_vv_offset_db=0.0
    )
    _create_synthetic_site(
        tmp_path / "raw" / "maipo_futian", "maipo_futian", fes=fes, true_lag_h=2.0, s1_vv_offset_db=-6.0
    )
    build_site_dataset(
        tmp_path / "raw" / "gaoqiao_shankou", "gaoqiao_shankou", proc_root / "gaoqiao_shankou",
        config=cfg, fes_query=fes, overwrite=True,
    )
    build_site_dataset(
        tmp_path / "raw" / "maipo_futian", "maipo_futian", proc_root / "maipo_futian",
        config=cfg, fes_query=fes, overwrite=True,
    )

    with pytest.raises(ValueError, match="requires explicit"):
        TidalInundationDataset(proc_root, "maipo_futian", split="loso_test")
    with pytest.raises(ValueError, match="LOSO leakage blocked"):
        TidalInundationDataset(proc_root, "maipo_futian", split="loso_test", train_sites=["gaoqiao_shankou", "maipo_futian"])
    with pytest.raises(ValueError, match="LOSO leakage blocked"):
        TidalInundationDataset(proc_root, "maipo_futian", split="loso_test", train_sites=["./maipo_futian"])
    with pytest.raises(ValueError, match="LOSO leakage blocked"):
        TidalInundationDataset(proc_root, "maipo_futian", split="loso_test", train_sites=["MAIPO_FUTIAN"])
    pooled_alias = compute_pooled_train_stats(proc_root, ["gaoqiao_shankou"])
    pooled_alias["sites"] = ["./maipo_futian"]
    with pytest.raises(ValueError, match="LOSO leakage blocked"):
        TidalInundationDataset(proc_root, "maipo_futian", split="loso_test", stats=pooled_alias)
    with pytest.raises(ValueError, match="use_offshore_tide=True"):
        TidalInundationDataset(
            proc_root, "maipo_futian", split="loso_test", train_sites=["gaoqiao_shankou"], use_offshore_tide=False
        )
    with pytest.raises(ValueError, match="include_static_canopy_prior=True"):
        TidalInundationDataset(
            proc_root, "maipo_futian", split="loso_test", train_sites=["gaoqiao_shankou"],
            include_static_canopy_prior=True, allow_optical_prior_ablation=True,
        )
    pooled_no_sites = compute_pooled_train_stats(proc_root, ["gaoqiao_shankou"])
    pooled_no_sites.pop("sites")
    with pytest.raises(ValueError, match="non-empty `sites`"):
        TidalInundationDataset(proc_root, "maipo_futian", split="loso_test", stats=pooled_no_sites)

    ds_loso_tr = TidalInundationDataset(proc_root, ["gaoqiao_shankou"], split="loso_train", mode="single_frame")
    assert ds_loso_tr.use_offshore_tide is True

    (proc_root / "maipo_futian" / "train_stats.npz").unlink()
    assert not (proc_root / "maipo_futian" / "train_stats.npz").exists()

    ds_loso = TidalInundationDataset(
        proc_root, "maipo_futian", split="loso_test", mode="single_frame", train_sites=["gaoqiao_shankou"]
    )
    assert ds_loso.use_offshore_tide is True
    assert ds_loso.tide_stats == ds_loso_tr.tide_stats
    pooled = compute_pooled_train_stats(proc_root, ["gaoqiao_shankou"])
    tr_single = load_site_train_stats(proc_root / "gaoqiao_shankou")
    assert np.allclose(pooled["s1_mean"], tr_single["s1_mean"], atol=1e-6)
    assert np.allclose(ds_loso.s1_mean, pooled["s1_mean"], atol=1e-6)

    z_te = zarr.open_group(str(proc_root / "maipo_futian" / "maipo_futian.zarr"), mode="r")
    h_off_0 = float(z_te["s1"]["h_offshore_m"][0])
    h_lag_0 = float(z_te["s1"]["h_eff_m"][0])
    assert abs(h_off_0 - h_lag_0) > 0.1
    sample0 = ds_loso[0]
    assert float(sample0["h_eff_m"][0]) == pytest.approx(h_off_0, abs=1e-6)

def test_dataloader_all_modes_shapes_dtypes_and_inund_valid_masks(tmp_path: Path, monkeypatch) -> None:
    fes = _MockFES(amplitude_m=1.2)
    cfg = load_dataset_config()
    cfg["coastal_conn"]["seed_min_px"] = 10000
    raw_root = tmp_path / "raw"
    proc_root = tmp_path / "proc"

    _create_synthetic_site(
        raw_root / "maipo_futian",
        "maipo_futian",
        fes=fes,
        true_lag_h=1.5,
        include_cloud_and_warn=True,
        low_db_probe_coord=(10, 10),
        nodata_s1_coord=(15, 15),
        unmatched_s1_idx=0,
    )
    build_site_dataset(
        raw_root / "maipo_futian",
        "maipo_futian",
        proc_root / "maipo_futian",
        config=cfg,
        fes_query=fes,
        overwrite=True,
    )

    with pytest.raises(ValueError, match="Optical-label circularity guard"):
        TidalInundationDataset(proc_root, "maipo_futian", split="train", include_static_canopy_prior=True)

    ds_sf = TidalInundationDataset(proc_root, "maipo_futian", split="train", mode="single_frame")
    dl_sf = create_tidal_dataloader(ds_sf, batch_size=4, shuffle=False, num_workers=0, pin_memory=False)
    batch_sf = next(iter(dl_sf))
    B, T, H, W = 4, 1, 128, 128
    assert "static_canopy_prior" not in batch_sf
    assert batch_sf["s1"].shape == (B, T, 2, H, W) and batch_sf["s1"].dtype == torch.float32
    assert batch_sf["s1_valid"].shape == (B, T, H, W) and batch_sf["s1_valid"].dtype == torch.bool
    assert batch_sf["tide_state"].shape == (B, T, 5) and batch_sf["tide_state"].dtype == torch.float32
    assert batch_sf["h_eff_m"].shape == (B, T) and batch_sf["h_eff_m"].dtype == torch.float32
    assert batch_sf["dh_dt_mh"].shape == (B, T) and batch_sf["dh_dt_mh"].dtype == torch.float32
    assert batch_sf["tide_valid"].shape == (B, T) and batch_sf["tide_valid"].dtype == torch.bool
    assert batch_sf["frame_valid"].shape == (B, T) and batch_sf["frame_valid"].dtype == torch.bool
    assert batch_sf["inund_target"].shape == (B, T, H, W) and batch_sf["inund_target"].dtype == torch.float32
    assert batch_sf["inund_valid"].shape == (B, T, H, W) and batch_sf["inund_valid"].dtype == torch.bool
    assert batch_sf["inund_weight"].shape == (B, T) and batch_sf["inund_weight"].dtype == torch.float32
    assert batch_sf["hydro_obs_target"].shape == (B, H, W) and batch_sf["hydro_obs_target"].dtype == torch.float32
    assert batch_sf["hydro_obs_valid"].shape == (B, H, W) and batch_sf["hydro_obs_valid"].dtype == torch.bool
    assert batch_sf["hydro_n_clear"].shape == (B, H, W) and batch_sf["hydro_n_clear"].dtype == torch.int32
    assert batch_sf["zone_target"].shape == (B, H, W) and batch_sf["zone_target"].dtype == torch.int64
    assert batch_sf["zone_valid"].shape == (B, H, W) and batch_sf["zone_valid"].dtype == torch.bool
    assert batch_sf["dist_to_water_m"].shape == (B, H, W) and batch_sf["dist_to_water_m"].dtype == torch.float32
    assert batch_sf["coastal_conn"].shape == (B, H, W) and batch_sf["coastal_conn"].dtype == torch.bool
    assert batch_sf["mono_pair_valid"].shape == (B,) and batch_sf["mono_pair_valid"].dtype == torch.bool
    assert batch_sf["mono_same_phase"].shape == (B,) and batch_sf["mono_same_phase"].dtype == torch.bool
    assert len(batch_sf["meta"]) == B

    for k, v in batch_sf.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            assert torch.isfinite(v).all(), f"Non-finite value in single_frame[{k!r}]"

    assert batch_sf["meta"][0]["patch_yx"] == (0, 0)
    assert bool(batch_sf["s1_valid"][0, 0, 10, 10]) is True
    assert float(batch_sf["s1"][0, 0, 0, 10, 10]) != 0.0
    assert float(batch_sf["s1"][0, 0, 1, 10, 10]) != 0.0

    ds_all_sp = TidalInundationDataset(proc_root, "maipo_futian", split="test_spatial", mode="single_frame")
    unmatched_items = [
        ds_all_sp[i] for i in range(len(ds_all_sp))
        if ds_all_sp[i]["meta"]["scene_ids"] == ["s1_00"]
    ]
    assert len(unmatched_items) > 0
    assert not bool(unmatched_items[0]["inund_valid"].any())
    assert float(unmatched_items[0]["inund_weight"][0]) == 0.0

    cloud_donor_sample = None
    matched_sample = None
    for idx in range(len(ds_sf)):
        item = ds_sf[idx]
        if item["meta"]["patch_yx"] == (0, 0) and float(item["inund_weight"][0]) > 0.0:
            if matched_sample is None:
                matched_sample = item
            did = item["meta"]["donor_scene_ids"][0]
            if did is not None and int(did.split("_")[1]) % 3 == 0:
                cloud_donor_sample = item
                break
    assert matched_sample is not None

    assert bool(matched_sample["s1_valid"][0, 15, 15]) is False
    assert float(matched_sample["s1"][0, 0, 15, 15]) == 0.0
    assert bool(matched_sample["inund_valid"][0, 15, 15]) is False
    assert float(matched_sample["inund_target"][0, 15, 15]) == 0.0
    assert bool(matched_sample["s1_valid"][0, 15, 16]) is True
    assert bool(matched_sample["inund_valid"][0, 15, 16]) is True
    assert float(matched_sample["inund_target"][0, 15, 16]) == 1.0

    assert not bool(matched_sample["coastal_conn"][25:40, 121:127].any())
    assert not bool(matched_sample["inund_valid"][0, 25:40, 121:127].any())

    assert cloud_donor_sample is not None, "Expected at least one matched train sample with a cloudy S2 donor"
    assert not bool(cloud_donor_sample["inund_valid"][0, 10:20, 40:50].any())
    assert bool(cloud_donor_sample["inund_valid"][0, 22:28, 40:50].all())

    with pytest.warns(UserWarning, match="static_canopy_prior"):
        ds_mp = TidalInundationDataset(
            proc_root, "maipo_futian", split="train", mode="mono_pair",
            include_static_canopy_prior=True, allow_optical_prior_ablation=True,
        )
    assert len(ds_mp) > 0
    dl_mp = create_tidal_dataloader(ds_mp, batch_size=4, shuffle=False, num_workers=0, pin_memory=False)
    batch_mp = next(iter(dl_mp))
    assert batch_mp["s1"].shape == (4, 2, 2, 128, 128)
    assert batch_mp["static_canopy_prior"].shape == (4, 4, 128, 128)
    assert torch.isfinite(batch_mp["static_canopy_prior"]).all()
    assert bool(batch_mp["mono_pair_valid"].all())
    dh_pair = batch_mp["h_eff_m"][:, 1] - batch_mp["h_eff_m"][:, 0]
    assert bool((dh_pair >= 0.30 - 1e-5).all())

    for sp_name in ("val", "test_double", "test_spatial", "loso_train"):
        use_prior = sp_name == "test_double"
        ds_sp = TidalInundationDataset(
            proc_root, "maipo_futian", split=sp_name, mode="single_frame",
            include_static_canopy_prior=use_prior,
        )
        assert len(ds_sp) > 0
        b_sp = next(iter(create_tidal_dataloader(ds_sp, batch_size=2, shuffle=False)))
        for k, v in b_sp.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                assert torch.isfinite(v).all(), f"Non-finite in split={sp_name}[{k!r}]"

    ds_ts = TidalInundationDataset(proc_root, "maipo_futian", split="train", mode="temporal_stack", temporal_stack_len=16)
    dl_ts = create_tidal_dataloader(ds_ts, batch_size=2, shuffle=False, num_workers=0, pin_memory=False)
    batch_ts = next(iter(dl_ts))
    assert batch_ts["s1"].shape == (2, 16, 2, 128, 128)
    assert batch_ts["frame_valid"].shape == (2, 16)
    assert bool(batch_ts["frame_valid"][:, 0].all())
    assert not bool(batch_ts["frame_valid"][:, -1].any())
    assert not bool(batch_ts["inund_valid"][:, -1].any())
    for k, v in batch_ts.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            assert torch.isfinite(v).all(), f"Non-finite value in temporal_stack[{k!r}]"

    import src.data.build_dataset as bmod
    monkeypatch.setattr(bmod, "FES2022Query", lambda _d: fes)
    cli_out = tmp_path / "cli_proc"
    rc = build_main([
        "--config", "configs/dataset.yaml",
        "--sites", "maipo_futian",
        "--raw_dir", str(raw_root),
        "--processed_dir", str(cli_out),
        "--fes_dir", str(tmp_path),
        "--overwrite",
    ])
    assert rc == 0
    assert (cli_out / "maipo_futian" / "maipo_futian.zarr").exists()
    assert (cli_out / "maipo_futian" / "train_stats.npz").exists()

def test_lag_identifiability_gates_and_fallback() -> None:
    fes = _MockFES(amplitude_m=1.2)
    mjd_s2 = 59580.0 + np.arange(12, dtype=np.float64) * 5.13
    mjd_s1 = 59580.5 + np.arange(12, dtype=np.float64) * 5.17

    s2_sig_ok = fes.eval_mjd(mjd_s2 - 1.5 / 24.0)
    s1_sig_ok = fes.eval_mjd(mjd_s1 - 1.5 / 24.0)
    res_ok = fit_train_only_tidal_lag(fes, 113.9, 22.4, mjd_s2, s2_sig_ok, mjd_s1, s1_sig_ok)
    assert res_ok["lag_identified"] is True
    assert res_ok["tau_train_h"] == pytest.approx(1.5, abs=1e-6)
    assert res_ok["fallback_reasons"] == []

    s2_sig_neg = fes.eval_mjd(mjd_s2 - (-2.0) / 24.0)
    s1_sig_pos = fes.eval_mjd(mjd_s1 - 2.0 / 24.0)
    res_con = fit_train_only_tidal_lag(fes, 113.9, 22.4, mjd_s2, s2_sig_neg, mjd_s1, s1_sig_pos)
    assert res_con["lag_identified"] is False
    assert res_con["tau_train_h"] == 0.0
    assert "s1_s2_peaks_inconsistent" in res_con["fallback_reasons"]

    s2_sig_bnd = fes.eval_mjd(mjd_s2 - 3.5 / 24.0)
    s1_sig_bnd = fes.eval_mjd(mjd_s1 - 3.5 / 24.0)
    res_bnd = fit_train_only_tidal_lag(
        fes, 113.9, 22.4, mjd_s2, s2_sig_bnd, mjd_s1, s1_sig_bnd, lag_min_h=-3.5, lag_max_h=3.5
    )
    assert res_bnd["lag_identified"] is False
    assert res_bnd["tau_train_h"] == 0.0
    assert "peak_on_search_boundary" in res_bnd["fallback_reasons"]
