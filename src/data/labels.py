"""Coastal connectivity, spatio-temporal splitting, lag gating, and label rules."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, stats

from src.data.fes_query import iso_to_mjd
from src.data.inspect_gee_exports import (
    S2_B2_ZERO_GAP_WARN_FRAC,
    S2_HAZE_MODERATE_B2,
    S2_HAZE_SEVERE_B2,
    S2_MIN_CLEAR6_WARN,
    S2_MIN_SCENE_CLEAR6_EXCLUDE,
    S2_WATER_SWIR_ANOMALY_B11,
)

IGNORE_INDEX: int = 255
S1_NODATA_INT16: int = -32768
DEM_NODATA_INT16: int = -32768
S2_REFL_SCALE: float = 0.0001
S2_REFL_NODATA_INT16: int = -32768
S2_REFL_INT16_SCALE: float = 10000.0
S2_REFL_INT16_MAX: int = 15000
S2_REFL_BAND_ORDER: Tuple[str, ...] = ("B2", "B3", "B4", "B8", "B11", "B12")

SPLIT_TO_ID: Dict[str, int] = {"train": 0, "val": 1, "test": 2}
ID_TO_SPLIT: Dict[int, str] = {0: "train", 1: "val", 2: "test"}
STRIP_PATTERN_DEFAULT: Tuple[str, ...] = ("train", "val", "train", "test", "train")

ZONE_NAMES: Dict[int, str] = {
    0: "permanent_water",
    1: "intertidal_flat",
    2: "flooded_mangrove",
    3: "dry_core_mangrove",
    4: "upland_non_mangrove",
}

_EIGHT_CONN = np.ones((3, 3), dtype=np.int8)

def decode_s1_db_and_valid(
    raw_int16: np.ndarray,
    sentinel: int = S1_NODATA_INT16,
    scale: float = 0.01,
    reduce_channel_axis: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(raw_int16)
    if np.issubdtype(raw.dtype, np.floating):
        elem_valid = np.isfinite(raw) & (raw != float(sentinel))
    else:
        elem_valid = raw != int(sentinel)

    if reduce_channel_axis is not None:
        valid = np.all(elem_valid, axis=reduce_channel_axis)
        bcast_valid = np.expand_dims(valid, axis=reduce_channel_axis)
    else:
        valid = elem_valid
        bcast_valid = elem_valid

    db = np.where(
        bcast_valid,
        raw.astype(np.float32) * np.float32(scale),
        np.float32(np.nan),
    )
    return db, valid.astype(bool, copy=False)

def decode_dem_m(
    dem_raw: np.ndarray,
    nodata: int = DEM_NODATA_INT16,
    scale: float = 0.01,
) -> np.ndarray:
    arr = np.asarray(dem_raw)
    if np.issubdtype(arr.dtype, np.floating):
        valid = np.isfinite(arr) & (arr != float(nodata))
        return np.where(valid, arr.astype(np.float32) * np.float32(scale), np.float32(np.nan))
    valid = arr != int(nodata)
    return np.where(valid, arr.astype(np.float32) * np.float32(scale), np.float32(np.nan))

def encode_s2_refl_int16(
    b2: np.ndarray,
    b3: np.ndarray,
    b4: np.ndarray,
    b8: np.ndarray,
    b11: np.ndarray,
    b12: np.ndarray,
    scl: np.ndarray,
    *,
    refl_scale: float = S2_REFL_SCALE,
    sentinel: int = S2_REFL_NODATA_INT16,
    int16_scale: float = S2_REFL_INT16_SCALE,
    max_int16: int = S2_REFL_INT16_MAX,
) -> Tuple[np.ndarray, np.ndarray]:
    bands = [np.asarray(b) for b in (b2, b3, b4, b8, b11, b12)]
    scl_arr = np.asarray(scl)
    h, w = scl_arr.shape

    rad_valid = np.isin(scl_arr, [4, 5, 6, 7])
    for b_arr in bands:
        if b_arr.shape != (h, w):
            raise ValueError(f"S2 reflectance band shape {b_arr.shape} does not match SCL shape {(h, w)}.")
        if np.issubdtype(b_arr.dtype, np.floating):
            rad_valid &= np.isfinite(b_arr) & (b_arr >= 0.0)
        else:
            rad_valid &= b_arr >= 0

    out = np.full((6, h, w), int(sentinel), dtype=np.int16)
    if rad_valid.any():
        factor = float(refl_scale) * float(int16_scale)
        for ci, b_arr in enumerate(bands):
            scaled = np.rint(b_arr[rad_valid].astype(np.float64) * factor)
            clipped = np.clip(scaled, 0.0, float(max_int16)).astype(np.int16)
            out[ci, rad_valid] = clipped
    return out, rad_valid.astype(bool, copy=False)

def decode_s2_refl_and_valid(
    raw_int16: np.ndarray,
    sentinel: int = S2_REFL_NODATA_INT16,
    scale: float = 1e-4,
    reduce_channel_axis: Optional[int] = -3,
) -> Tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(raw_int16)
    if np.issubdtype(raw.dtype, np.floating):
        elem_valid = np.isfinite(raw) & (raw != float(sentinel)) & (raw >= 0.0)
    else:
        elem_valid = (raw != int(sentinel)) & (raw >= 0)

    if reduce_channel_axis is not None and raw.ndim >= 3:
        axis = int(reduce_channel_axis)
        if axis < 0:
            axis += raw.ndim
        valid = np.all(elem_valid, axis=axis)
        bcast_valid = np.expand_dims(valid, axis=axis)
    else:
        valid = elem_valid
        bcast_valid = elem_valid

    refl = np.where(
        bcast_valid,
        raw.astype(np.float32) * np.float32(scale),
        np.float32(np.nan),
    )
    return refl, valid.astype(bool, copy=False)

def compute_coastal_connectivity(
    wc: np.ndarray,
    murray: np.ndarray,
    jrc: np.ndarray,
    dem_raw: np.ndarray,
    *,
    seed_min_px: int = 10000,
    seed_min_jrc_mean: float = 60.0,
    fallback_min_jrc_mean: float = 50.0,
    low_dem_max_m: float = 8.0,
    jrc_open_water_min: float = 80.0,
    jrc_conduct_min: float = 5.0,
    dem_nodata: int = DEM_NODATA_INT16,
    dem_scale: float = 0.01,
    pixel_size_m: float = 10.0,
) -> Dict[str, Any]:
    wc_arr = np.asarray(wc)
    murray_arr = np.asarray(murray)
    jrc_arr = np.asarray(jrc, dtype=np.float64)
    dem_m = decode_dem_m(dem_raw, nodata=dem_nodata, scale=dem_scale)

    h, w = wc_arr.shape
    open_water = (wc_arr == 80) | (jrc_arr >= float(jrc_open_water_min))
    ow_labels, n_comp = ndimage.label(open_water)

    selected_seeds: List[Dict[str, Any]] = []
    rejected_interior_big: List[Dict[str, Any]] = []
    rejected_border_small: List[Dict[str, Any]] = []
    used_fallback = False

    if n_comp > 0:
        flat_lbl = ow_labels.ravel()
        sizes = np.bincount(flat_lbl, minlength=n_comp + 1)
        jrc_sums = np.bincount(flat_lbl, weights=jrc_arr.ravel(), minlength=n_comp + 1)

        top_ids = set(np.unique(ow_labels[0, :]).tolist()) - {0}
        bot_ids = set(np.unique(ow_labels[h - 1, :]).tolist()) - {0}
        left_ids = set(np.unique(ow_labels[:, 0]).tolist()) - {0}
        right_ids = set(np.unique(ow_labels[:, w - 1]).tolist()) - {0}
        border_ids = top_ids | bot_ids | left_ids | right_ids

        fallback_candidates: List[Tuple[int, float, int, Dict[str, Any]]] = []

        for cid in range(1, n_comp + 1):
            sz = int(sizes[cid])
            if sz <= 0:
                continue
            jrc_mean = float(jrc_sums[cid] / sz)
            touches = cid in border_ids
            edges = []
            if touches:
                if cid in top_ids:
                    edges.append("N")
                if cid in bot_ids:
                    edges.append("S")
                if cid in left_ids:
                    edges.append("W")
                if cid in right_ids:
                    edges.append("E")

            info = {
                "label_id": int(cid),
                "size_px": sz,
                "jrc_mean": round(jrc_mean, 3),
                "touches_border": bool(touches),
                "edges": edges,
            }

            if touches and sz >= int(seed_min_px) and jrc_mean >= float(seed_min_jrc_mean):
                selected_seeds.append(info)
            elif (not touches) and sz >= int(seed_min_px):
                info["reason"] = "interior_not_touching_border"
                rejected_interior_big.append(info)
            elif touches:
                reasons = []
                if sz < int(seed_min_px):
                    reasons.append("size_below_min")
                if jrc_mean < float(seed_min_jrc_mean):
                    reasons.append("jrc_mean_below_min")
                info["reason"] = ",".join(reasons)
                rejected_border_small.append(info)
                if jrc_mean >= float(fallback_min_jrc_mean):
                    fallback_candidates.append((sz, jrc_mean, -cid, info))

        if not selected_seeds and fallback_candidates:
            fallback_candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
            chosen = dict(fallback_candidates[0][3])
            chosen_cid = chosen["label_id"]
            chosen.pop("reason", None)
            chosen["fallback"] = True
            selected_seeds.append(chosen)
            rejected_border_small = [
                x for x in rejected_border_small if x["label_id"] != chosen_cid
            ]
            used_fallback = True

    selected_ids = [s["label_id"] for s in selected_seeds]
    if selected_ids:
        coastal_seed = np.isin(ow_labels, selected_ids)
    else:
        coastal_seed = np.zeros((h, w), dtype=bool)

    low_non_urban = (
        np.isfinite(dem_m)
        & (dem_m <= float(low_dem_max_m))
        & (wc_arr != 50)
        & (wc_arr != 40)
    )
    tidal_conduct = (
        coastal_seed
        | (wc_arr == 95)
        | (murray_arr == 1)
        | ((wc_arr == 90) & low_non_urban)
        | ((jrc_arr >= float(jrc_conduct_min)) & low_non_urban)
    )

    conduct_labels, _ = ndimage.label(tidal_conduct, structure=_EIGHT_CONN)
    seed_conduct_ids = np.unique(conduct_labels[coastal_seed])
    seed_conduct_ids = seed_conduct_ids[seed_conduct_ids > 0]
    if seed_conduct_ids.size > 0:
        coastal_conn = np.isin(conduct_labels, seed_conduct_ids)
    else:
        coastal_conn = np.zeros((h, w), dtype=bool)

    if n_comp > 0:
        conn_counts_by_ow = np.bincount(
            ow_labels[coastal_conn].ravel(), minlength=n_comp + 1
        )
    else:
        conn_counts_by_ow = np.zeros((1,), dtype=np.int64)

    rejected_interior_connected_total_px = 0
    for rec in rejected_interior_big:
        cid = int(rec["label_id"])
        cpx = int(conn_counts_by_ow[cid])
        rec["connected_px_in_coastal_conn"] = cpx
        rec["connected_frac"] = round(float(cpx / max(int(rec["size_px"]), 1)), 4)
        rejected_interior_connected_total_px += cpx

    for rec in rejected_border_small:
        cid = int(rec["label_id"])
        cpx = int(conn_counts_by_ow[cid])
        rec["connected_px_in_coastal_conn"] = cpx
        rec["connected_frac"] = round(float(cpx / max(int(rec["size_px"]), 1)), 4)

    water_anchor = coastal_conn & ((wc_arr == 80) | (murray_arr == 1))
    if water_anchor.any():
        dist_to_water_m = (
            ndimage.distance_transform_edt(~water_anchor).astype(np.float32)
            * np.float32(pixel_size_m)
        )
    else:
        max_dist = float(math.hypot(h, w) * float(pixel_size_m))
        dist_to_water_m = np.full((h, w), max_dist, dtype=np.float32)

    seed_audit = {
        "n_open_water_components": int(n_comp),
        "seed_min_px": int(seed_min_px),
        "seed_min_jrc_mean": float(seed_min_jrc_mean),
        "fallback_min_jrc_mean": float(fallback_min_jrc_mean),
        "used_fallback": bool(used_fallback),
        "coastal_seed_px": int(coastal_seed.sum()),
        "coastal_conn_px": int(coastal_conn.sum()),
        "rejected_interior_connected_total_px": int(rejected_interior_connected_total_px),
        "selected_seeds": selected_seeds,
        "rejected_interior_big": rejected_interior_big,
        "rejected_border_small": rejected_border_small,
    }
    return {
        "coastal_seed": coastal_seed,
        "coastal_conn": coastal_conn,
        "dist_to_water_m": dist_to_water_m,
        "dem_m": dem_m,
        "seed_audit": seed_audit,
    }

def select_static_strip_axis(mg_mask: np.ndarray) -> str:
    ys, xs = np.nonzero(np.asarray(mg_mask, dtype=bool))
    if ys.size == 0:
        return "row"
    std_y = float(np.std(ys.astype(np.float64)))
    std_x = float(np.std(xs.astype(np.float64)))
    return "row" if std_y >= std_x else "col"

def build_spatial_strip_masks(
    height: int,
    width: int,
    axis: str,
    buffer_px: int = 16,
    strip_pattern: Sequence[str] = STRIP_PATTERN_DEFAULT,
) -> Dict[str, Any]:
    if axis not in ("row", "col"):
        raise ValueError(f"Unsupported strip axis: {axis!r}; expected 'row' or 'col'.")
    if buffer_px < 0:
        raise ValueError(f"buffer_px must be >= 0, got {buffer_px}")

    n_strips = len(strip_pattern)
    length = int(height if axis == "row" else width)
    edges = [int(v) for v in np.round(np.linspace(0, length, n_strips + 1)).astype(int)]
    edges[0] = 0
    edges[-1] = length

    raw_split = np.full((height, width), -1, dtype=np.int8)
    for idx, sp_name in enumerate(strip_pattern):
        sid = SPLIT_TO_ID[sp_name]
        s0, s1 = edges[idx], edges[idx + 1]
        if axis == "row":
            raw_split[s0:s1, :] = sid
        else:
            raw_split[:, s0:s1] = sid

    half = (int(buffer_px) + 1) // 2
    safe_split = raw_split.copy()
    safe_masks: Dict[str, np.ndarray] = {}

    for sp_name, sid in SPLIT_TO_ID.items():
        own = raw_split == sid
        if half > 0:
            other = (raw_split >= 0) & (~own)
            other_dilated = (
                ndimage.maximum_filter(
                    other.astype(np.uint8),
                    size=2 * half + 1,
                    mode="constant",
                    cval=0,
                )
                > 0
            )
            safe = own & (~other_dilated)
        else:
            safe = own.copy()
        safe_masks[sp_name] = safe
        safe_split[own & (~safe)] = -1

    return {
        "axis": axis,
        "buffer_px": int(buffer_px),
        "half_erode_px": int(half),
        "strip_pattern": list(strip_pattern),
        "strip_edges": edges,
        "raw_split": raw_split,
        "safe_split": safe_split,
        "safe_masks": safe_masks,
    }

def extract_split_patches(
    safe_masks: Dict[str, np.ndarray],
    patch_size: int = 128,
    stride_train: int = 64,
    stride_eval: int = 128,
) -> Dict[str, List[Tuple[int, int]]]:
    patches_by_split: Dict[str, List[Tuple[int, int]]] = {}
    for sp_name in ("train", "val", "test"):
        mask = np.asarray(safe_masks[sp_name], dtype=bool)
        stride = int(stride_train if sp_name == "train" else stride_eval)
        comp_lbl, n_comp = ndimage.label(mask)
        slices = ndimage.find_objects(comp_lbl)
        coords: List[Tuple[int, int]] = []
        for cid in range(1, n_comp + 1):
            sl = slices[cid - 1]
            if sl is None:
                continue
            y0, y1 = int(sl[0].start), int(sl[0].stop)
            x0, x1 = int(sl[1].start), int(sl[1].stop)
            if (y1 - y0) < patch_size or (x1 - x0) < patch_size:
                continue
            for y in range(y0, y1 - patch_size + 1, stride):
                for x in range(x0, x1 - patch_size + 1, stride):
                    if bool(mask[y : y + patch_size, x : x + patch_size].all()):
                        coords.append((int(y), int(x)))
        patches_by_split[sp_name] = coords
    return patches_by_split

def extract_full_roi_patches(
    height: int,
    width: int,
    patch_size: int = 128,
    stride: int = 128,
) -> List[Tuple[int, int]]:
    if height < patch_size or width < patch_size:
        return []
    coords: List[Tuple[int, int]] = []
    for y in range(0, height - patch_size + 1, int(stride)):
        for x in range(0, width - patch_size + 1, int(stride)):
            coords.append((int(y), int(x)))
    return coords

def verify_cross_split_buffer(
    patches_by_split: Dict[str, Sequence[Tuple[int, int]]],
    patch_size: int,
    min_buffer_px: int = 16,
) -> Dict[str, Optional[int]]:
    split_names = [k for k in ("train", "val", "test") if k in patches_by_split]
    pair_gaps: Dict[str, Optional[int]] = {}
    global_min: Optional[int] = None

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            p1 = np.asarray(patches_by_split[s1], dtype=np.int64).reshape(-1, 2)
            p2 = np.asarray(patches_by_split[s2], dtype=np.int64).reshape(-1, 2)
            key = f"{s1}_vs_{s2}"
            if p1.shape[0] == 0 or p2.shape[0] == 0:
                pair_gaps[key] = None
                continue

            dy = np.maximum(
                0,
                np.maximum(
                    p2[None, :, 0] - (p1[:, None, 0] + int(patch_size)),
                    p1[:, None, 0] - (p2[None, :, 0] + int(patch_size)),
                ),
            )
            dx = np.maximum(
                0,
                np.maximum(
                    p2[None, :, 1] - (p1[:, None, 1] + int(patch_size)),
                    p1[:, None, 1] - (p2[None, :, 1] + int(patch_size)),
                ),
            )
            cheb_gap = np.maximum(dy, dx)
            min_gap = int(cheb_gap.min())
            if min_gap < int(min_buffer_px):
                bad_idx = np.unravel_index(int(np.argmin(cheb_gap)), cheb_gap.shape)
                c1 = tuple(int(v) for v in p1[bad_idx[0]])
                c2 = tuple(int(v) for v in p2[bad_idx[1]])
                raise AssertionError(
                    f"Cross-split buffer violation between {s1}{c1} and {s2}{c2} "
                    f"(patch_size={patch_size}): Chebyshev gap={min_gap} px < required {min_buffer_px} px."
                )
            pair_gaps[key] = min_gap
            global_min = min_gap if global_min is None else min(global_min, min_gap)

    pair_gaps["min_gap_px"] = global_min
    return pair_gaps

def assign_temporal_blocks_metadata_only(
    s1_mjd: np.ndarray,
    s2_mjd: np.ndarray,
    h_off_s1: np.ndarray,
    h_off_s2: np.ndarray,
    block_days: float = 14.0,
    ratios: Tuple[float, float, float] = (0.60, 0.20, 0.20),
) -> Dict[str, Any]:
    s1_t = np.asarray(s1_mjd, dtype=np.float64)
    s2_t = np.asarray(s2_mjd, dtype=np.float64)
    h1 = np.asarray(h_off_s1, dtype=np.float64)
    h2 = np.asarray(h_off_s2, dtype=np.float64)

    if s1_t.shape[0] != h1.shape[0] or s2_t.shape[0] != h2.shape[0]:
        raise ValueError("MJD and offshore tide array lengths must match for S1 and S2.")
    if block_days <= 0:
        raise ValueError(f"block_days must be > 0, got {block_days}")

    ratio_arr = np.asarray(ratios, dtype=np.float64)
    if ratio_arr.shape != (3,) or np.any(ratio_arr <= 0):
        raise ValueError(f"ratios must be 3 positive floats, got {ratios}")
    ratio_arr = ratio_arr / ratio_arr.sum()

    all_mjd = np.concatenate([s1_t, s2_t])
    finite_mjd = all_mjd[np.isfinite(all_mjd)]
    if finite_mjd.size == 0:
        raise ValueError("No finite MJD timestamps provided for temporal splitting.")
    mjd0 = float(finite_mjd.min())

    all_h = np.concatenate([h1, h2])
    finite_h = all_h[np.isfinite(all_h)]
    if finite_h.size >= 3:
        q33, q67 = [float(v) for v in np.percentile(finite_h, [33.3333, 66.6667])]
    elif finite_h.size > 0:
        med = float(np.median(finite_h))
        q33, q67 = med, med
    else:
        q33, q67 = 0.0, 0.0

    def _tide_bin(val: float) -> int:
        if not np.isfinite(val):
            return 1
        if val <= q33:
            return 0
        if val <= q67:
            return 1
        return 2

    s1_blocks = np.floor((s1_t - mjd0) / float(block_days)).astype(np.int64)
    s2_blocks = np.floor((s2_t - mjd0) / float(block_days)).astype(np.int64)

    blocks: Dict[int, Dict[str, Any]] = {}
    for idx, bid in enumerate(s1_blocks.tolist()):
        b = blocks.setdefault(
            int(bid),
            {"bid": int(bid), "n_s1": 0, "n_s2": 0, "s1_bins": np.zeros(3), "s2_bins": np.zeros(3)},
        )
        b["n_s1"] += 1
        b["s1_bins"][_tide_bin(float(h1[idx]))] += 1.0

    for idx, bid in enumerate(s2_blocks.tolist()):
        b = blocks.setdefault(
            int(bid),
            {"bid": int(bid), "n_s1": 0, "n_s2": 0, "s1_bins": np.zeros(3), "s2_bins": np.zeros(3)},
        )
        b["n_s2"] += 1
        b["s2_bins"][_tide_bin(float(h2[idx]))] += 1.0

    split_names = ("train", "val", "test")
    total_s1 = float(len(s1_t))
    total_s2 = float(len(s2_t))
    total_s1_bins = sum((b["s1_bins"] for b in blocks.values()), np.zeros(3))
    total_s2_bins = sum((b["s2_bins"] for b in blocks.values()), np.zeros(3))

    target_s1 = ratio_arr * total_s1
    target_s2 = ratio_arr * total_s2
    target_s1_bins = ratio_arr[:, None] * total_s1_bins[None, :]
    target_s2_bins = ratio_arr[:, None] * total_s2_bins[None, :]

    cur_s1 = np.zeros(3, dtype=np.float64)
    cur_s2 = np.zeros(3, dtype=np.float64)
    cur_s1_bins = np.zeros((3, 3), dtype=np.float64)
    cur_s2_bins = np.zeros((3, 3), dtype=np.float64)
    cur_blocks = np.zeros(3, dtype=np.int64)

    ordered_blocks = sorted(
        blocks.values(),
        key=lambda b: (-(b["n_s1"] + b["n_s2"]), -b["n_s2"], b["bid"]),
    )

    def _split_cost(si: int, add_s1: float, add_s2: float, add_b1: np.ndarray, add_b2: np.ndarray) -> float:
        c = 0.0
        if total_s1 > 0:
            c += ((cur_s1[si] + add_s1 - target_s1[si]) / max(target_s1[si], 1.0)) ** 2
            c += 0.5 * float(
                np.sum(((cur_s1_bins[si] + add_b1 - target_s1_bins[si]) / np.maximum(target_s1_bins[si], 1.0)) ** 2)
            )
        if total_s2 > 0:
            c += 1.25 * ((cur_s2[si] + add_s2 - target_s2[si]) / max(target_s2[si], 1.0)) ** 2
            c += 0.75 * float(
                np.sum(((cur_s2_bins[si] + add_b2 - target_s2_bins[si]) / np.maximum(target_s2_bins[si], 1.0)) ** 2)
            )
        return c

    block_assignments: Dict[int, str] = {}
    n_blocks = len(ordered_blocks)
    for pos, blk in enumerate(ordered_blocks):
        rem = n_blocks - pos
        empty_splits = [si for si in range(3) if cur_blocks[si] == 0]
        if n_blocks >= 3 and len(empty_splits) == rem:
            candidates = empty_splits
        else:
            candidates = [0, 1, 2]

        best_si = candidates[0]
        best_delta = float("inf")
        for si in candidates:
            old_c = _split_cost(si, 0.0, 0.0, np.zeros(3), np.zeros(3))
            new_c = _split_cost(si, float(blk["n_s1"]), float(blk["n_s2"]), blk["s1_bins"], blk["s2_bins"])
            delta = new_c - old_c
            if delta < best_delta - 1e-12:
                best_delta = delta
                best_si = si

        block_assignments[int(blk["bid"])] = split_names[best_si]
        cur_s1[best_si] += float(blk["n_s1"])
        cur_s2[best_si] += float(blk["n_s2"])
        cur_s1_bins[best_si] += blk["s1_bins"]
        cur_s2_bins[best_si] += blk["s2_bins"]
        cur_blocks[best_si] += 1

    s1_splits = [block_assignments[int(bid)] for bid in s1_blocks.tolist()]
    s2_splits = [block_assignments[int(bid)] for bid in s2_blocks.tolist()]

    def _min_gap_hours(split_a: str, split_b: str) -> Optional[float]:
        ta = np.concatenate([
            s1_t[[s == split_a for s in s1_splits]],
            s2_t[[s == split_a for s in s2_splits]],
        ])
        tb = np.concatenate([
            s1_t[[s == split_b for s in s1_splits]],
            s2_t[[s == split_b for s in s2_splits]],
        ])
        if ta.size == 0 or tb.size == 0:
            return None
        diff_h = np.abs(ta[:, None] - tb[None, :]) * 24.0
        return round(float(diff_h.min()), 4)

    summary = {}
    for si, sp in enumerate(split_names):
        summary[sp] = {
            "n_blocks": int(cur_blocks[si]),
            "n_s1": int(cur_s1[si]),
            "n_s2": int(cur_s2[si]),
            "s1_tide_tertile_counts": [int(v) for v in cur_s1_bins[si].tolist()],
            "s2_tide_tertile_counts": [int(v) for v in cur_s2_bins[si].tolist()],
        }

    return {
        "block_days": float(block_days),
        "mjd0": mjd0,
        "tide_tertiles_m": [round(q33, 4), round(q67, 4)],
        "s1_block_ids": [int(v) for v in s1_blocks.tolist()],
        "s2_block_ids": [int(v) for v in s2_blocks.tolist()],
        "s1_splits": s1_splits,
        "s2_splits": s2_splits,
        "block_assignments": {str(k): v for k, v in sorted(block_assignments.items())},
        "min_train_test_gap_hours": _min_gap_hours("train", "test"),
        "min_train_val_gap_hours": _min_gap_hours("train", "val"),
        "summary": summary,
    }

def query_tide_and_rate(
    fes_query: Any,
    lon: float,
    lat: float,
    mjd: np.ndarray,
    lag_h: float = 0.0,
    half_window_h: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mjd_arr = np.asarray(mjd, dtype=np.float64)
    if mjd_arr.size == 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int16),
        )

    lon_a = np.array([float(lon)], dtype=np.float64)
    lat_a = np.array([float(lat)], dtype=np.float64)
    mjd_eff = mjd_arr - float(lag_h) / 24.0
    mjd_plus = mjd_eff + float(half_window_h) / 24.0
    mjd_minus = mjd_eff - float(half_window_h) / 24.0

    h_c, f_c = fes_query.query_vectorized(
        lon_a, lat_a, mjd_eff, mode="timeseries", fill_nan=False, return_flags=True, dtype=np.float64
    )
    h_p, _ = fes_query.query_vectorized(
        lon_a, lat_a, mjd_plus, mode="timeseries", fill_nan=False, return_flags=True, dtype=np.float64
    )
    h_m, _ = fes_query.query_vectorized(
        lon_a, lat_a, mjd_minus, mode="timeseries", fill_nan=False, return_flags=True, dtype=np.float64
    )

    h_1d = np.asarray(h_c[0], dtype=np.float64)
    dh_dt_1d = (np.asarray(h_p[0], dtype=np.float64) - np.asarray(h_m[0], dtype=np.float64)) / (
        2.0 * float(half_window_h)
    )
    flags_1d = np.asarray(f_c[0], dtype=np.int16)
    return h_1d.astype(np.float32), dh_dt_1d.astype(np.float32), flags_1d

def compute_astronomical_tide_ref(
    fes_query: Any,
    lon: float,
    lat: float,
    *,
    start_utc: str = "2022-01-01T00:00:00Z",
    n_hours: int = 17520,
    half_window_h: float = 0.5,
) -> Dict[str, Any]:
    mjd0 = float(iso_to_mjd([start_utc])[0])
    mjd_grid = mjd0 + np.arange(int(n_hours), dtype=np.float64) / 24.0
    h, dh, flags = query_tide_and_rate(
        fes_query, lon, lat, mjd_grid, lag_h=0.0, half_window_h=half_window_h
    )
    h_v = h[np.isfinite(h)].astype(np.float64)
    dh_v = dh[np.isfinite(dh)].astype(np.float64)
    if h_v.size > 0:
        h_mean = float(np.mean(h_v))
        h_std = float(np.std(h_v))
        p05, p10, p90, p95 = [float(v) for v in np.percentile(h_v, [5, 10, 90, 95])]
    else:
        h_mean, h_std, p05, p10, p90, p95 = 0.0, 1.0, -1.0, -0.8, 0.8, 1.0
    dh_std = float(np.std(dh_v)) if dh_v.size > 0 else 1.0
    return {
        "start_utc": str(start_utc),
        "n_hours": int(n_hours),
        "n_valid": int(h_v.size),
        "h_mean": round(h_mean, 6),
        "h_std": round(h_std, 6),
        "dh_dt_std": round(dh_std, 6),
        "p05": round(p05, 6),
        "p10": round(p10, 6),
        "p90": round(p90, 6),
        "p95": round(p95, 6),
        "tidal_range_p05_p95_m": round(p95 - p05, 6),
        "n_extrapolated_flags": int(np.sum(flags < 0)),
    }

def get_intertidal_probe_candidates(
    train_space: np.ndarray,
    coastal_conn: np.ndarray,
    wc: np.ndarray,
    murray: np.ndarray,
    jrc: np.ndarray,
) -> Dict[str, np.ndarray]:
    tr = np.asarray(train_space, dtype=bool)
    cc = np.asarray(coastal_conn, dtype=bool)
    non_mg = np.asarray(wc) != 95
    jrc_a = np.asarray(jrc)
    mur_a = np.asarray(murray)

    jrc_10_90 = tr & cc & non_mg & (jrc_a >= 10) & (jrc_a < 90)
    murray_non_perm = tr & cc & non_mg & (mur_a == 1) & (jrc_a < 90)
    union_non_perm = jrc_10_90 | murray_non_perm
    coastal_lt95 = tr & cc & non_mg & (jrc_a < 95)
    coastal_non_mg = tr & cc & non_mg
    return {
        "union_jrc10_90_murray_non_perm": union_non_perm,
        "jrc_10_90_intertidal": jrc_10_90,
        "murray_non_perm_intertidal": murray_non_perm,
        "coastal_non_mg_jrc_lt95": coastal_lt95,
        "coastal_non_mg": coastal_non_mg,
    }

def select_train_intertidal_probe_mask(
    train_space: np.ndarray,
    coastal_conn: np.ndarray,
    wc: np.ndarray,
    murray: np.ndarray,
    jrc: np.ndarray,
    min_probe_px: int = 1000,
) -> Tuple[np.ndarray, str]:
    cands = get_intertidal_probe_candidates(train_space, coastal_conn, wc, murray, jrc)
    if int(cands["union_jrc10_90_murray_non_perm"].sum()) >= int(min_probe_px):
        return cands["union_jrc10_90_murray_non_perm"], "union_jrc10_90_murray_non_perm"

    relaxed_min = max(50, int(min_probe_px) // 5)
    if int(cands["jrc_10_90_intertidal"].sum()) >= relaxed_min:
        return cands["jrc_10_90_intertidal"], "jrc_10_90_intertidal"

    if int(cands["murray_non_perm_intertidal"].sum()) >= relaxed_min:
        return cands["murray_non_perm_intertidal"], "murray_non_perm_intertidal"

    if int(cands["union_jrc10_90_murray_non_perm"].sum()) > 0:
        return cands["union_jrc10_90_murray_non_perm"], "union_jrc10_90_murray_non_perm"

    if int(cands["coastal_non_mg_jrc_lt95"].sum()) > 0:
        return cands["coastal_non_mg_jrc_lt95"], "coastal_non_mg_jrc_lt95"

    return cands["coastal_non_mg"], "coastal_non_mg"

def _corr_mean_r_rho(x: np.ndarray, y: np.ndarray, min_n: int) -> Optional[float]:
    valid = np.isfinite(x) & np.isfinite(y)
    if int(valid.sum()) < int(min_n):
        return None
    xv = x[valid].astype(np.float64)
    yv = y[valid].astype(np.float64)
    if float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return None
    r = float(stats.pearsonr(xv, yv)[0])
    rho = float(stats.spearmanr(xv, yv)[0])
    if not (np.isfinite(r) and np.isfinite(rho)):
        return None
    return 0.5 * (r + rho)

def _find_curve_peak(
    lags: Sequence[float], scores: Sequence[Optional[float]]
) -> Tuple[Optional[float], Optional[float]]:
    best_lag: Optional[float] = None
    best_val: Optional[float] = None
    for tau, val in zip(lags, scores):
        if val is None or not np.isfinite(val):
            continue
        if best_val is None or val > best_val + 1e-12:
            best_val = float(val)
            best_lag = float(tau)
        elif abs(val - best_val) <= 1e-12 and best_lag is not None:
            if abs(tau) < abs(best_lag) - 1e-12 or (
                abs(abs(tau) - abs(best_lag)) <= 1e-12 and tau > best_lag
            ):
                best_val = float(val)
                best_lag = float(tau)
    return best_lag, best_val

def fit_train_only_tidal_lag(
    fes_query: Any,
    lon: float,
    lat: float,
    s2_train_mjd: np.ndarray,
    s2_train_probe_water_frac: np.ndarray,
    s1_train_mjd: Optional[np.ndarray] = None,
    s1_train_probe_neg_vv: Optional[np.ndarray] = None,
    *,
    lag_min_h: float = -3.5,
    lag_max_h: float = 3.5,
    lag_step_h: float = 0.5,
    min_s2_scenes: int = 4,
    min_s1_scenes: int = 5,
    min_identifiable_score: float = 0.25,
    min_margin_over_zero: float = 0.05,
    max_sensor_peak_diff_h: float = 1.5,
    min_sensor_peak_score: float = 0.15,
    probe_source: str = "custom",
    probe_px: int = 0,
) -> Dict[str, Any]:
    n_steps = int(round((lag_max_h - lag_min_h) / lag_step_h)) + 1
    lags = [round(float(lag_min_h + k * lag_step_h), 4) for k in range(n_steps)]

    s2_mjd_a = np.asarray(s2_train_mjd, dtype=np.float64)
    s2_wf_a = np.asarray(s2_train_probe_water_frac, dtype=np.float64)
    s1_mjd_a = np.asarray(s1_train_mjd, dtype=np.float64) if s1_train_mjd is not None else np.zeros((0,), dtype=np.float64)
    s1_nv_a = np.asarray(s1_train_probe_neg_vv, dtype=np.float64) if s1_train_probe_neg_vv is not None else np.zeros((0,), dtype=np.float64)

    lon_a = np.array([float(lon)], dtype=np.float64)
    lat_a = np.array([float(lat)], dtype=np.float64)

    lag_curve: List[Dict[str, Any]] = []
    s2_scores: List[Optional[float]] = []
    s1_scores: List[Optional[float]] = []
    comb_scores: List[Optional[float]] = []
    score_at_zero: Optional[float] = None

    for tau in lags:
        s2_score: Optional[float] = None
        if s2_mjd_a.size >= int(min_s2_scenes):
            h_s2, _ = fes_query.query_vectorized(
                lon_a, lat_a, s2_mjd_a - tau / 24.0,
                mode="timeseries", fill_nan=False, return_flags=True, dtype=np.float64,
            )
            s2_score = _corr_mean_r_rho(s2_wf_a, np.asarray(h_s2[0], dtype=np.float64), min_n=min_s2_scenes)

        s1_score: Optional[float] = None
        if s1_mjd_a.size >= int(min_s1_scenes):
            h_s1, _ = fes_query.query_vectorized(
                lon_a, lat_a, s1_mjd_a - tau / 24.0,
                mode="timeseries", fill_nan=False, return_flags=True, dtype=np.float64,
            )
            s1_score = _corr_mean_r_rho(s1_nv_a, np.asarray(h_s1[0], dtype=np.float64), min_n=min_s1_scenes)

        if s2_score is not None and s1_score is not None:
            combined: Optional[float] = 0.5 * (s2_score + s1_score)
        elif s2_score is not None:
            combined = s2_score
        elif s1_score is not None:
            combined = s1_score
        else:
            combined = None

        s2_scores.append(s2_score)
        s1_scores.append(s1_score)
        comb_scores.append(combined)
        if abs(tau) <= 1e-6:
            score_at_zero = combined

        lag_curve.append({
            "lag_h": tau,
            "s2_score": round(s2_score, 5) if s2_score is not None else None,
            "s1_score": round(s1_score, 5) if s1_score is not None else None,
            "combined_score": round(combined, 5) if combined is not None else None,
        })

    best_tau, best_score = _find_curve_peak(lags, comb_scores)
    s2_peak_lag, s2_peak_score = _find_curve_peak(lags, s2_scores)
    s1_peak_lag, s1_peak_score = _find_curve_peak(lags, s1_scores)

    fallback_reasons: List[str] = []
    margin_over_zero: Optional[float] = None
    on_boundary = False

    if best_tau is None or best_score is None or best_score <= 0.0:
        fallback_reasons.append("no_positive_combined_peak")
    else:
        if best_score < float(min_identifiable_score):
            fallback_reasons.append("best_score_below_min")
        on_boundary = (
            abs(best_tau - float(lag_min_h)) <= 1e-6
            or abs(best_tau - float(lag_max_h)) <= 1e-6
        )
        if on_boundary:
            fallback_reasons.append("peak_on_search_boundary")
        if score_at_zero is not None:
            margin_over_zero = float(best_score - score_at_zero)
            if abs(best_tau) > 1e-6 and margin_over_zero < float(min_margin_over_zero) - 1e-12:
                fallback_reasons.append("insufficient_margin_over_zero")

        peak_idx = lags.index(best_tau)
        s2_at_peak = s2_scores[peak_idx]
        s1_at_peak = s1_scores[peak_idx]
        if s2_at_peak is not None and s1_at_peak is not None:
            if s2_at_peak <= 0.0 or s1_at_peak <= 0.0:
                fallback_reasons.append("sensor_nonpositive_at_peak")
            if (
                s2_peak_lag is not None
                and s1_peak_lag is not None
                and s2_peak_score is not None
                and s1_peak_score is not None
                and s2_peak_score >= float(min_sensor_peak_score)
                and s1_peak_score >= float(min_sensor_peak_score)
                and abs(s1_peak_lag - s2_peak_lag) > float(max_sensor_peak_diff_h) + 1e-6
            ):
                fallback_reasons.append("s1_s2_peaks_inconsistent")

    lag_identified = len(fallback_reasons) == 0
    used_fallback = not lag_identified
    tau_final = float(best_tau) if lag_identified and best_tau is not None else 0.0

    return {
        "tau_train_h": tau_final,
        "raw_peak_lag_h": best_tau,
        "lag_identified": bool(lag_identified),
        "used_fallback": bool(used_fallback),
        "fallback_reasons": fallback_reasons,
        "probe_source": probe_source,
        "probe_px": int(probe_px),
        "best_score": round(best_score, 5) if best_score is not None else None,
        "score_at_zero": round(score_at_zero, 5) if score_at_zero is not None else None,
        "margin_over_zero": round(margin_over_zero, 5) if margin_over_zero is not None else None,
        "on_search_boundary": bool(on_boundary),
        "s2_peak_lag_h": s2_peak_lag,
        "s2_peak_score": round(s2_peak_score, 5) if s2_peak_score is not None else None,
        "s1_peak_lag_h": s1_peak_lag,
        "s1_peak_score": round(s1_peak_score, 5) if s1_peak_score is not None else None,
        "n_s2_train_valid": int(np.isfinite(s2_wf_a).sum()),
        "n_s1_train_valid": int(np.isfinite(s1_nv_a).sum()),
        "lag_curve": lag_curve,
    }

def encode_tide_state(
    h_m: np.ndarray,
    dh_dt_mh: np.ndarray,
    h_mean: float,
    h_std: float,
    dh_dt_std: float,
    p05: float,
    p95: float,
) -> Tuple[np.ndarray, np.ndarray]:
    h = np.asarray(h_m, dtype=np.float64)
    dh = np.asarray(dh_dt_mh, dtype=np.float64)
    valid = np.isfinite(h) & np.isfinite(dh)

    h_safe = np.where(valid, h, 0.0)
    dh_safe = np.where(valid, dh, 0.0)

    h_std_s = max(float(h_std), 1e-6)
    dh_std_s = max(float(dh_dt_std), 1e-6)
    span_s = max(float(p95) - float(p05), 1e-6)

    h_norm = (h_safe - float(h_mean)) / h_std_s
    dh_dt_norm = dh_safe / dh_std_s
    hypot = np.hypot(h_norm, dh_dt_norm)
    hypot_safe = np.maximum(hypot, 1e-6)
    phase_sin = np.where(hypot > 1e-6, dh_dt_norm / hypot_safe, 0.0)
    phase_cos = np.where(hypot > 1e-6, h_norm / hypot_safe, 0.0)
    h_rel_range = np.clip((h_safe - float(p05)) / span_s, -0.5, 1.5)

    state = np.stack([h_norm, dh_dt_norm, phase_sin, phase_cos, h_rel_range], axis=-1).astype(np.float32)
    state = np.where(valid[..., None], state, np.float32(0.0))
    return state, valid.astype(bool, copy=False)

def evaluate_s2_scene_qc_on_mask(
    b2: np.ndarray,
    b3: np.ndarray,
    b4: np.ndarray,
    b8: np.ndarray,
    b11: np.ndarray,
    b12: np.ndarray,
    scl: np.ndarray,
    wc: np.ndarray,
    jrc: np.ndarray,
    dem_m: np.ndarray,
    *,
    domain_mask: Optional[np.ndarray] = None,
    upland_dem_min_m: float = 10.0,
    refl_scale: float = S2_REFL_SCALE,
    min_stat_px: int = 20,
) -> Dict[str, Any]:
    if domain_mask is not None:
        dom = np.asarray(domain_mask, dtype=bool)
    else:
        dom = np.ones(wc.shape, dtype=bool)
    dom_px = int(dom.sum())
    if dom_px == 0:
        return {
            "qc_tier": "exclude",
            "qc_flags": ["empty_domain"],
            "clear6_frac": 0.0,
            "b2_zero_frac": 0.0,
            "upland_b2_med": None,
            "deep_water_b11_med": None,
            "domain_px": 0,
        }

    b2_d = b2[dom]
    b3_d = b3[dom]
    b4_d = b4[dom]
    b8_d = b8[dom]
    b11_d = b11[dom]
    b12_d = b12[dom]
    scl_d = scl[dom]
    wc_d = wc[dom]
    jrc_d = jrc[dom]
    dem_d = dem_m[dom]

    scl_clear = np.isin(scl_d, [4, 5, 6, 7])
    clear6 = scl_clear & (b2_d > 0) & (b3_d > 0) & (b4_d > 0) & (b8_d > 0) & (b11_d > 0) & (b12_d > 0)
    clear6_frac = float(clear6.mean())
    b2_zero_frac = float((scl_clear & (b2_d <= 0)).mean())

    up_m = (wc_d == 10) & np.isfinite(dem_d) & (dem_d >= float(upland_dem_min_m)) & clear6
    dw_m = (wc_d == 80) & (jrc_d >= 95) & clear6
    upland_b2_med = (
        float(np.median(b2_d[up_m]) * float(refl_scale)) if int(up_m.sum()) >= int(min_stat_px) else None
    )
    deep_water_b11_med = (
        float(np.median(b11_d[dw_m]) * float(refl_scale)) if int(dw_m.sum()) >= int(min_stat_px) else None
    )

    qc_flags: List[str] = []
    if clear6_frac < float(S2_MIN_SCENE_CLEAR6_EXCLUDE):
        qc_flags.append("near_zero_clear6")
    if upland_b2_med is not None and upland_b2_med >= float(S2_HAZE_SEVERE_B2):
        qc_flags.append("haze_severe")
    elif upland_b2_med is not None and upland_b2_med >= float(S2_HAZE_MODERATE_B2):
        qc_flags.append("haze_moderate")
    if deep_water_b11_med is not None and deep_water_b11_med >= float(S2_WATER_SWIR_ANOMALY_B11):
        qc_flags.append("water_swir_anomaly")
    if b2_zero_frac >= float(S2_B2_ZERO_GAP_WARN_FRAC):
        qc_flags.append("b2_zero_gap")
    if float(S2_MIN_SCENE_CLEAR6_EXCLUDE) <= clear6_frac < float(S2_MIN_CLEAR6_WARN):
        qc_flags.append("low_clear6")

    if any(f in qc_flags for f in ("near_zero_clear6", "haze_severe", "water_swir_anomaly")):
        qc_tier = "exclude"
    elif qc_flags:
        qc_tier = "warn"
    else:
        qc_tier = "clean"

    return {
        "qc_tier": qc_tier,
        "qc_flags": qc_flags,
        "clear6_frac": round(clear6_frac, 4),
        "b2_zero_frac": round(b2_zero_frac, 4),
        "upland_b2_med": round(upland_b2_med, 4) if upland_b2_med is not None else None,
        "deep_water_b11_med": round(deep_water_b11_med, 4) if deep_water_b11_med is not None else None,
        "domain_px": dom_px,
    }

def select_s2_ref_eval_scene(
    s2_split_ids: Sequence[Any],
    s2_qc_tiers_train_space: Sequence[str],
    s2_clear6_frac_train_space: Sequence[float],
    s2_h_offshore_m: Sequence[float],
    s2_dh_dt_offshore_mh: Sequence[float],
    *,
    s2_scene_ids: Optional[Sequence[str]] = None,
    s2_mjd: Optional[Sequence[float]] = None,
    min_clear6_frac: float = 0.90,
    relaxed_clear6_frac: float = 0.80,
    min_dh_dt_mh: float = -0.15,
) -> Dict[str, Any]:
    n = len(s2_split_ids)
    if not (
        len(s2_qc_tiers_train_space) == n
        and len(s2_clear6_frac_train_space) == n
        and len(s2_h_offshore_m) == n
        and len(s2_dh_dt_offshore_mh) == n
    ):
        raise ValueError("All S2 metadata sequences passed to select_s2_ref_eval_scene must have equal length.")
    if n == 0:
        raise RuntimeError("Cannot select S2_ref_eval from empty S2 archive.")

    h_off = np.asarray(s2_h_offshore_m, dtype=np.float64)
    dh_off = np.asarray(s2_dh_dt_offshore_mh, dtype=np.float64)
    c6 = np.asarray(s2_clear6_frac_train_space, dtype=np.float64)
    tiers = [str(t) for t in s2_qc_tiers_train_space]

    def _is_train_split(val: Any) -> bool:
        if isinstance(val, str):
            return val == "train"
        return int(val) == SPLIT_TO_ID["train"]

    base_indices = [
        i
        for i in range(n)
        if _is_train_split(s2_split_ids[i])
        and np.isfinite(h_off[i])
        and np.isfinite(dh_off[i])
        and np.isfinite(c6[i])
    ]
    if not base_indices:
        raise RuntimeError("No train_time S2 scenes with finite offshore tide available for S2_ref_eval.")

    min_c6 = float(min_clear6_frac)
    rel_c6 = float(relaxed_clear6_frac)
    min_dh = float(min_dh_dt_mh)

    tiers_cascade: List[Tuple[bool, Optional[str], List[int]]] = [
        (
            False,
            None,
            [
                i
                for i in base_indices
                if tiers[i] == "clean" and c6[i] >= min_c6 - 1e-12 and dh_off[i] >= min_dh - 1e-12
            ],
        ),
        (
            True,
            "relaxed_dh_dt",
            [i for i in base_indices if tiers[i] == "clean" and c6[i] >= min_c6 - 1e-12],
        ),
        (
            True,
            "relaxed_clear6_0.80",
            [
                i
                for i in base_indices
                if tiers[i] == "clean" and c6[i] >= rel_c6 - 1e-12 and dh_off[i] >= min_dh - 1e-12
            ],
        ),
        (
            True,
            "relaxed_clear6_0.80_and_dh_dt",
            [i for i in base_indices if tiers[i] == "clean" and c6[i] >= rel_c6 - 1e-12],
        ),
        (
            True,
            "allow_warn",
            [
                i
                for i in base_indices
                if tiers[i] in ("clean", "warn")
                and c6[i] >= rel_c6 - 1e-12
                and dh_off[i] >= min_dh - 1e-12
            ],
        ),
        (
            True,
            "allow_warn_and_dh_dt",
            [i for i in base_indices if tiers[i] in ("clean", "warn") and c6[i] >= rel_c6 - 1e-12],
        ),
    ]

    chosen: Optional[int] = None
    fallback_used = False
    fallback_reason: Optional[str] = None
    for fb_flag, fb_reason, cands in tiers_cascade:
        if cands:
            cands_sorted = sorted(cands, key=lambda idx: (float(h_off[idx]), -float(c6[idx]), int(idx)))
            chosen = int(cands_sorted[0])
            fallback_used = bool(fb_flag)
            fallback_reason = fb_reason
            break

    if chosen is None:
        raise RuntimeError(
            f"No eligible non-excluded train_time S2 scene meets the relaxed clear6 floor "
            f"(>= {rel_c6:.2f}) for S2_ref_eval reservation."
        )

    return {
        "zarr_idx": int(chosen),
        "scene_id": str(s2_scene_ids[chosen]) if s2_scene_ids is not None else f"s2_{chosen}",
        "mjd": float(s2_mjd[chosen]) if s2_mjd is not None else float("nan"),
        "h_offshore_m": float(h_off[chosen]),
        "dh_dt_offshore_mh": float(dh_off[chosen]),
        "clear6_frac_train_space": float(c6[chosen]),
        "qc_tier_train_space": str(tiers[chosen]),
        "fallback_used": bool(fallback_used),
        "fallback_reason": fallback_reason,
        "emergency_fallback": bool(fallback_reason == "emergency_any_clear"),
    }

def compute_s2_scene_water_and_ndvi(
    b2: np.ndarray,
    b3: np.ndarray,
    b4: np.ndarray,
    b8: np.ndarray,
    b11: np.ndarray,
    b12: np.ndarray,
    scl: np.ndarray,
    coastal_conn: np.ndarray,
    wc: np.ndarray,
    *,
    refl_scale: float = S2_REFL_SCALE,
    mndwi_water_min: float = 0.0,
    vis_mean_max: float = 0.15,
) -> Dict[str, np.ndarray]:
    clear6 = (
        np.isin(scl, [4, 5, 6, 7])
        & (b2 > 0)
        & (b3 > 0)
        & (b4 > 0)
        & (b8 > 0)
        & (b11 > 0)
        & (b12 > 0)
    )
    sc = np.float32(refl_scale)
    b2_f = b2.astype(np.float32) * sc
    b3_f = b3.astype(np.float32) * sc
    b4_f = b4.astype(np.float32) * sc
    b8_f = b8.astype(np.float32) * sc
    b11_f = b11.astype(np.float32) * sc

    mndwi = (b3_f - b11_f) / (b3_f + b11_f + np.float32(1e-6))
    ndvi = (b8_f - b4_f) / (b8_f + b4_f + np.float32(1e-6))
    vis_mean = (b2_f + b3_f + b4_f) / np.float32(3.0)

    water_raw = clear6 & (mndwi > np.float32(mndwi_water_min)) & (vis_mean < np.float32(vis_mean_max))

    cc = np.asarray(coastal_conn, dtype=bool)
    wc_a = np.asarray(wc)

    s2_water_mask = np.full(wc_a.shape, IGNORE_INDEX, dtype=np.uint8)
    s2_water_mask[water_raw & cc] = 1
    s2_water_mask[clear6 & (~water_raw) & (~((~cc) & (wc_a == 80)))] = 0

    return {
        "s2_water_mask": s2_water_mask,
        "clear6": clear6,
        "water_raw": water_raw,
        "ndvi": ndvi,
        "mndwi": mndwi,
    }

def compute_five_class_labels(
    c_cnt: np.ndarray,
    w_cnt: np.ndarray,
    ndvi_sum: np.ndarray,
    n_scenes: int,
    wc: np.ndarray,
    murray: np.ndarray,
    coastal_conn: np.ndarray,
    *,
    spatial_mask: Optional[np.ndarray] = None,
    min_clear_abs: int = 6,
    min_clear_frac: float = 0.4,
    c0_hydro_min: float = 0.90,
    c1_hydro_min: float = 0.05,
    c1_min_water_cnt: int = 2,
    c1_ndvi_max: float = 0.30,
    c2_hydro_min: float = 0.05,
    c2_min_water_cnt: int = 2,
) -> Dict[str, Any]:
    c_a = np.asarray(c_cnt, dtype=np.int32)
    w_a = np.asarray(w_cnt, dtype=np.int32)
    ndvi_s = np.asarray(ndvi_sum, dtype=np.float64)
    wc_a = np.asarray(wc)
    mur_a = np.asarray(murray)
    cc = np.asarray(coastal_conn, dtype=bool)
    mg = wc_a == 95

    h, w = wc_a.shape
    if n_scenes <= 0:
        min_clear = int(min_clear_abs)
        obs_valid = np.zeros((h, w), dtype=bool)
    else:
        min_clear = min(int(n_scenes), max(int(min_clear_abs), int(float(min_clear_frac) * int(n_scenes))))
        obs_valid = c_a >= min_clear

    denom = np.maximum(c_a, 1).astype(np.float64)
    h_obs_raw = np.where(c_a > 0, w_a / denom, 0.0)
    ndvi_mean = np.where(c_a > 0, ndvi_s / denom, 0.0)

    c0 = obs_valid & cc & (~mg) & (h_obs_raw >= float(c0_hydro_min))
    c1 = (
        obs_valid
        & cc
        & (~mg)
        & (~c0)
        & (
            ((h_obs_raw >= float(c1_hydro_min)) & (w_a >= int(c1_min_water_cnt)) & (ndvi_mean < float(c1_ndvi_max)))
            | ((mur_a == 1) & (ndvi_mean < float(c1_ndvi_max)))
        )
    )
    c2 = obs_valid & cc & mg & (h_obs_raw >= float(c2_hydro_min)) & (w_a >= int(c2_min_water_cnt))
    c3 = obs_valid & mg & (w_a == 0)
    c4 = (
        obs_valid
        & (~mg)
        & (~c0)
        & (~c1)
        & (w_a == 0)
        & (wc_a != 80)
        & (mur_a != 1)
        & (~(cc & (wc_a == 90)))
    )

    overlap = (
        c0.astype(np.int8)
        + c1.astype(np.int8)
        + c2.astype(np.int8)
        + c3.astype(np.int8)
        + c4.astype(np.int8)
    )
    if int(overlap.max()) > 1:
        raise AssertionError("Five-class label masks are not mutually exclusive!")

    zone = np.full((h, w), IGNORE_INDEX, dtype=np.uint8)
    zone[c0] = 0
    zone[c1] = 1
    zone[c2] = 2
    zone[c3] = 3
    zone[c4] = 4

    inland_water = (~cc) & ((w_a > 0) | (wc_a == 80))
    hydro_obs_valid = obs_valid & (~inland_water)
    hydro_obs = np.where(hydro_obs_valid, h_obs_raw, 0.0).astype(np.float32)
    hydro_n_clear = np.clip(c_a, 0, 32767).astype(np.int16)

    if spatial_mask is not None:
        sp = np.asarray(spatial_mask, dtype=bool)
        zone = np.where(sp, zone, np.uint8(IGNORE_INDEX))
        hydro_obs_valid = hydro_obs_valid & sp
        hydro_obs = np.where(hydro_obs_valid, hydro_obs, np.float32(0.0))
        hydro_n_clear = np.where(sp, hydro_n_clear, np.int16(0))
        eval_domain = sp
    else:
        eval_domain = np.ones((h, w), dtype=bool)

    zone_valid = zone != IGNORE_INDEX

    ign = eval_domain & (~zone_valid)
    ign_low_clear = ign & (~obs_valid)
    rem = ign & (~ign_low_clear)
    ign_inland_water = rem & inland_water
    rem = rem & (~ign_inland_water)
    ign_single_water = rem & (w_a == 1)
    rem = rem & (~ign_single_water)
    ign_veg_saltmarsh = rem & cc & (~mg) & (
        (wc_a == 90)
        | ((w_a >= int(c1_min_water_cnt)) & (ndvi_mean >= float(c1_ndvi_max)))
        | ((mur_a == 1) & (ndvi_mean >= float(c1_ndvi_max)))
    )
    ign_other = rem & (~ign_veg_saltmarsh)

    ignore_breakdown = {
        "total_ignore_px": int(ign.sum()),
        "low_clear_obs": int(ign_low_clear.sum()),
        "inland_water_or_pond": int(ign_inland_water.sum()),
        "single_water_obs": int(ign_single_water.sum()),
        "vegetated_saltmarsh": int(ign_veg_saltmarsh.sum()),
        "other_ambiguous": int(ign_other.sum()),
    }
    class_counts = {
        f"C{k}_{ZONE_NAMES[k]}": int((eval_domain & (zone == k)).sum())
        for k in range(5)
    }
    class_counts["ignore_255"] = int(ign.sum())

    return {
        "zone": zone,
        "zone_valid": zone_valid,
        "hydro_obs": hydro_obs,
        "hydro_obs_valid": hydro_obs_valid,
        "hydro_n_clear": hydro_n_clear,
        "min_clear_threshold": int(min_clear),
        "n_scenes": int(n_scenes),
        "class_counts": class_counts,
        "ignore_breakdown": ignore_breakdown,
    }

def classify_tide_phase(dh: float, slack_dh_dt_mh: float = 0.08) -> str:
    if not np.isfinite(dh):
        return "invalid"
    thr = float(slack_dh_dt_mh)
    if dh >= thr:
        return "flood"
    if dh <= -thr:
        return "ebb"
    return "slack"

def _summarize_tide_coverage(
    h_arr: np.ndarray, dh_arr: np.ndarray, slack_dh_dt_mh: float = 0.08
) -> Dict[str, Any]:
    h_f = np.asarray(h_arr, dtype=np.float64)
    dh_f = np.asarray(dh_arr, dtype=np.float64)
    valid = np.isfinite(h_f) & np.isfinite(dh_f)
    phase_counts = {"flood": 0, "ebb": 0, "slack": 0}
    for dh_val in dh_f[valid].tolist():
        p = classify_tide_phase(float(dh_val), slack_dh_dt_mh=slack_dh_dt_mh)
        if p in phase_counts:
            phase_counts[p] += 1
    hv = h_f[valid]
    return {
        "n_valid": int(hv.size),
        "min_h_m": round(float(hv.min()), 4) if hv.size > 0 else None,
        "max_h_m": round(float(hv.max()), 4) if hv.size > 0 else None,
        "phase_counts": phase_counts,
    }

def is_same_phase_or_both_slack(
    dh1: float,
    dh2: float,
    slack_dh_dt_mh: float = 0.08,
) -> bool:
    if not (np.isfinite(dh1) and np.isfinite(dh2)):
        return False
    thr = float(slack_dh_dt_mh)
    both_slack = (abs(dh1) < thr) and (abs(dh2) < thr)
    both_flood = (dh1 >= thr) and (dh2 >= thr)
    both_ebb = (dh1 <= -thr) and (dh2 <= -thr)
    return bool(both_slack or both_flood or both_ebb)

def match_s1_to_s2_donors(
    s1_mjd: np.ndarray,
    s1_h: np.ndarray,
    s1_dh_dt: np.ndarray,
    s1_scene_ids: Sequence[str],
    s2_mjd: np.ndarray,
    s2_h: np.ndarray,
    s2_dh_dt: np.ndarray,
    s2_scene_ids: Sequence[str],
    s2_qc_tiers: Sequence[str],
    *,
    s1_indices: Optional[Sequence[int]] = None,
    s2_indices: Optional[Sequence[int]] = None,
    s2_qc_filter: str = "usable",
    max_delta_h_m: float = 0.25,
    max_delta_t_days: float = 365.0,
    slack_dh_dt_mh: float = 0.08,
    dh_scale_m: float = 0.15,
    dt_scale_days: float = 365.0,
    min_eval_matched: int = 2,
    min_eval_unique_donors: int = 2,
) -> Dict[str, Any]:
    if s2_qc_filter not in ("usable", "clean_only"):
        raise ValueError(f"Unsupported s2_qc_filter: {s2_qc_filter!r}")
    allowed_tiers = {"clean", "warn"} if s2_qc_filter == "usable" else {"clean"}

    s1_mjd_a = np.asarray(s1_mjd, dtype=np.float64)
    s1_h_a = np.asarray(s1_h, dtype=np.float64)
    s1_dh_a = np.asarray(s1_dh_dt, dtype=np.float64)
    s2_mjd_a = np.asarray(s2_mjd, dtype=np.float64)
    s2_h_a = np.asarray(s2_h, dtype=np.float64)
    s2_dh_a = np.asarray(s2_dh_dt, dtype=np.float64)

    s1_idx_list = list(range(len(s1_mjd_a))) if s1_indices is None else [int(i) for i in s1_indices]
    s2_idx_list = list(range(len(s2_mjd_a))) if s2_indices is None else [int(i) for i in s2_indices]

    eligible_s2_positions = [
        j
        for j, tier in enumerate(s2_qc_tiers)
        if str(tier) in allowed_tiers
        and np.isfinite(s2_mjd_a[j])
        and np.isfinite(s2_h_a[j])
        and np.isfinite(s2_dh_a[j])
    ]

    matches: List[Dict[str, Any]] = []
    n_matched = 0
    matched_s1_pos: List[int] = []
    donor_reuse: Dict[str, int] = {}
    rej_counts: Dict[str, int] = {
        "invalid_tide": 0,
        "no_eligible_s2_candidates": 0,
        "no_candidate_within_dh": 0,
        "blocked_by_phase": 0,
        "blocked_by_dt": 0,
    }

    for i in range(len(s1_mjd_a)):
        t1 = float(s1_mjd_a[i])
        h1 = float(s1_h_a[i])
        dh1 = float(s1_dh_a[i])

        best_rec: Optional[Dict[str, Any]] = None
        best_key: Optional[Tuple[float, float, float, int]] = None
        reject_reason: Optional[str] = None

        if not (np.isfinite(t1) and np.isfinite(h1) and np.isfinite(dh1)):
            reject_reason = "invalid_tide"
        elif not eligible_s2_positions:
            reject_reason = "no_eligible_s2_candidates"
        else:
            any_dh = False
            any_dh_phase = False
            for j in eligible_s2_positions:
                abs_dh = abs(h1 - float(s2_h_a[j]))
                if abs_dh > float(max_delta_h_m) + 1e-12:
                    continue
                any_dh = True
                if not is_same_phase_or_both_slack(dh1, float(s2_dh_a[j]), slack_dh_dt_mh=slack_dh_dt_mh):
                    continue
                any_dh_phase = True
                abs_dt = abs(t1 - float(s2_mjd_a[j]))
                if abs_dt > float(max_delta_t_days) + 1e-12:
                    continue
                weight = float(
                    math.exp(-abs_dh / float(dh_scale_m))
                    * math.exp(-abs_dt / float(dt_scale_days))
                )
                cand_key = (weight, -abs_dh, -abs_dt, -j)
                if best_key is None or cand_key > best_key:
                    best_key = cand_key
                    best_rec = {
                        "s1_zarr_idx": int(s1_idx_list[i]),
                        "s1_scene_id": str(s1_scene_ids[i]),
                        "s1_phase": classify_tide_phase(dh1, slack_dh_dt_mh=slack_dh_dt_mh),
                        "matched": True,
                        "reject_reason": None,
                        "weight": round(weight, 6),
                        "donor_s2_zarr_idx": int(s2_idx_list[j]),
                        "donor_scene_id": str(s2_scene_ids[j]),
                        "donor_qc_tier": str(s2_qc_tiers[j]),
                        "delta_h_m": round(h1 - float(s2_h_a[j]), 5),
                        "abs_delta_h_m": round(abs_dh, 5),
                        "delta_t_days": round(t1 - float(s2_mjd_a[j]), 4),
                        "abs_delta_t_days": round(abs_dt, 4),
                    }
            if best_rec is None:
                if not any_dh:
                    reject_reason = "no_candidate_within_dh"
                elif not any_dh_phase:
                    reject_reason = "blocked_by_phase"
                else:
                    reject_reason = "blocked_by_dt"

        if best_rec is None:
            assert reject_reason is not None
            rej_counts[reject_reason] += 1
            matches.append({
                "s1_zarr_idx": int(s1_idx_list[i]),
                "s1_scene_id": str(s1_scene_ids[i]),
                "s1_phase": classify_tide_phase(dh1, slack_dh_dt_mh=slack_dh_dt_mh),
                "matched": False,
                "reject_reason": reject_reason,
                "weight": 0.0,
                "donor_s2_zarr_idx": -1,
                "donor_scene_id": None,
                "donor_qc_tier": None,
                "delta_h_m": None,
                "abs_delta_h_m": None,
                "delta_t_days": None,
                "abs_delta_t_days": None,
            })
        else:
            matches.append(best_rec)
            n_matched += 1
            matched_s1_pos.append(i)
            did = str(best_rec["donor_scene_id"])
            donor_reuse[did] = donor_reuse.get(did, 0) + 1

    n_s1 = len(s1_mjd_a)
    n_unique_donors = len(donor_reuse)
    donor_reuse_sorted = dict(sorted(donor_reuse.items(), key=lambda kv: (-kv[1], kv[0])))

    elig_idx = np.asarray(eligible_s2_positions, dtype=np.int64)
    s2_h_elig = s2_h_a[elig_idx] if elig_idx.size > 0 else np.zeros((0,), dtype=np.float64)
    s2_dh_elig = s2_dh_a[elig_idx] if elig_idx.size > 0 else np.zeros((0,), dtype=np.float64)
    m_idx = np.asarray(matched_s1_pos, dtype=np.int64)
    s1_h_matched = s1_h_a[m_idx] if m_idx.size > 0 else np.zeros((0,), dtype=np.float64)
    s1_dh_matched = s1_dh_a[m_idx] if m_idx.size > 0 else np.zeros((0,), dtype=np.float64)

    proxy_evaluable = bool(
        n_matched >= int(min_eval_matched) and n_unique_donors >= int(min_eval_unique_donors)
    )
    return {
        "s2_qc_filter": s2_qc_filter,
        "n_s1": int(n_s1),
        "n_s2_candidates": int(len(eligible_s2_positions)),
        "n_matched": int(n_matched),
        "n_unique_donors": int(n_unique_donors),
        "donor_reuse_counts": donor_reuse_sorted,
        "match_rate": round(float(n_matched / n_s1), 4) if n_s1 > 0 else 0.0,
        "min_eval_matched": int(min_eval_matched),
        "min_eval_unique_donors": int(min_eval_unique_donors),
        "proxy_evaluable": proxy_evaluable,
        "rejection_breakdown": rej_counts,
        "s1_tide_coverage": _summarize_tide_coverage(s1_h_a, s1_dh_a, slack_dh_dt_mh=slack_dh_dt_mh),
        "s2_tide_coverage": _summarize_tide_coverage(s2_h_elig, s2_dh_elig, slack_dh_dt_mh=slack_dh_dt_mh),
        "matched_s1_tide_coverage": _summarize_tide_coverage(
            s1_h_matched, s1_dh_matched, slack_dh_dt_mh=slack_dh_dt_mh
        ),
        "matches": matches,
    }
