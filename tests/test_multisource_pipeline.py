"""Unit and integration tests for multi-source data isolation, fusion, and evaluation."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np
import pytest
import zarr

from src.data.build_dataset import (
    _guard_not_legacy_processed_dir,
    build_site_dataset,
    load_dataset_config,
    main as build_dataset_main,
)
from src.data.dataset import (
    TidalInundationDataset,
    SiteArrayCache,
    compute_pooled_train_stats,
    create_tidal_dataloader,
    load_site_train_stats,
)
from src.data.labels import (
    IGNORE_INDEX,
    S2_REFL_NODATA_INT16,
    decode_s2_refl_and_valid,
    encode_tide_state,
    select_s2_ref_eval_scene,
)
from src.device import autocast_context, resolve_device
from src.eval.canopy_boundary_diag import (
    MJD_2023_START,
    _provenance_matches,
    compute_deseasonalized_radar_tide_slope,
    compute_paired_model_deltas,
    load_run_for_diagnostics,
    run_canopy_boundary_diagnostics,
)
from src.eval.evaluator import (
    _compute_binary_prob_metrics,
    evaluate_causal_tide_interventions,
    evaluate_dynamic_inundation,
    evaluate_monotonicity_and_tide_sweep,
    evaluate_static_tasks,
    evaluate_val_supported_tide_guard,
)
from src.models.baselines import (
    ALL_DEEP_MODEL_NAMES,
    MULTISOURCE_DEEP_MODEL_NAMES,
    S2RefOnlyUNetBaseline,
    build_model,
)
from src.models.multitask_losses import MultiTaskTidalLoss
from src.models.tdt_net import (
    UnifiedTDTNet,
    build_relative_tide_cond,
    sanitize_s2_ref_inputs,
)
from src.train import (
    EXPERIMENT_PRESETS,
    apply_experiment_preset,
    build_argparser as train_build_argparser,
    load_train_config,
    main as train_main,
    run_experiment,
    validate_experiment_preset,
)
from tests.test_dataset import _MockFES, _create_synthetic_site

def _build_ms_two_site_fixture(tmp_path: Path) -> Dict[str, Any]:
    cfg_ms = load_dataset_config(Path("configs/dataset.yaml"))
    cfg_ms["coastal_conn"]["seed_min_px"] = 10000

    raw_root = tmp_path / "raw"
    proc_root = tmp_path / "proc_ms"
    runs_root = tmp_path / "runs"

    site_specs = [
        ("site_a", _MockFES(amplitude_m=1.2), 1.0, 0.0),
        ("site_b", _MockFES(amplitude_m=1.8), 1.5, -1.5),
    ]
    meta_by_site: Dict[str, Any] = {}
    for sname, fes_obj, lag_h, vv_off in site_specs:
        _create_synthetic_site(
            raw_root / sname,
            sname,
            height=760,
            width=144,
            n_s1=24,
            n_s2=20,
            true_lag_h=lag_h,
            s1_vv_offset_db=vv_off,
            fes=fes_obj,
        )
        res = build_site_dataset(
            raw_root / sname,
            sname,
            proc_root / sname,
            config=cfg_ms,
            fes_query=fes_obj,
            coastal_ref=(113.92, 22.42),
            overwrite=True,
        )
        meta_by_site[sname] = res
    return {
        "raw_root": raw_root,
        "proc_root": proc_root,
        "runs_root": runs_root,
        "meta_by_site": meta_by_site,
    }

def _make_ms_train_cfg(
    proc_root: Path,
    runs_root: Path,
    *,
    model_name: str,
    protocol: str = "pooled",
    sites: Optional[List[str]] = None,
    target_site: Optional[str] = None,
    epochs: int = 1,
) -> Dict[str, Any]:
    cfg = load_train_config(Path("configs/train.yaml"))
    cfg["paths"]["processed_dir"] = str(proc_root)
    cfg["paths"]["runs_dir"] = str(runs_root)
    cfg["protocol"] = protocol
    cfg["sites"] = list(sites) if sites is not None else ["site_a", "site_b"]
    cfg["target_site"] = target_site
    cfg["model"]["name"] = model_name
    cfg["model"]["pretrained"] = False
    cfg["train"]["epochs"] = int(epochs)
    cfg["train"]["batch_size"] = 2
    cfg["train"]["eval_batch_size"] = 2
    cfg["train"]["amp_enabled"] = False
    cfg["train"]["mono_warmup_epochs"] = 0
    cfg["train"]["seed"] = 42
    cfg["data"]["temporal_stack_len"] = 4
    cfg["data"]["eval_stack_len"] = 4
    cfg["data"]["max_mono_pairs_per_patch"] = 4
    cfg["data"]["cache_in_memory"] = True
    cfg["eval"]["max_sweep_patches_per_site"] = 2
    return cfg

def test_ms_builder_guards_radiometric_valid_and_zero_overlap(tmp_path: Path) -> None:
    for bad_path in (
        Path("data/processed_sar"),
        Path("./data/processed_sar"),
        Path("data/processed_sar/maipo_futian"),
        Path("data/processed_sar/extra"),
        Path("data/processed_sar/extra/nested/site_x"),
        Path("DATA/PROCESSED_SAR/site_x"),
    ):
        with pytest.raises(ValueError, match="legacy"):
            _guard_not_legacy_processed_dir(bad_path, is_site_dir=(bad_path.name != "processed_sar"))

    cfg_write_only = load_dataset_config()
    cfg_write_only["s2_ref"]["write_s2_refl"] = True
    cfg_write_only["s2_ref"]["reserve_s2_ref_eval"] = False
    with pytest.raises(ValueError, match="legacy"):
        build_site_dataset(
            tmp_path / "nonexistent_raw",
            "site_x",
            Path("data/processed_sar/extra/site_x"),
            config=cfg_write_only,
            overwrite=True,
        )
    import yaml as _yaml

    cfg_cli_path = tmp_path / "write_only_cfg.yaml"
    cfg_cli_path.write_text(_yaml.safe_dump(cfg_write_only), encoding="utf-8")
    with pytest.raises(ValueError, match="legacy"):
        build_dataset_main(
            [
                "--config",
                str(cfg_cli_path),
                "--processed_dir",
                "data/processed_sar/extra",
                "--sites",
                "site_x",
            ]
        )

    sel_warn_ok = select_s2_ref_eval_scene(
        s2_split_ids=[0, 0],
        s2_qc_tiers_train_space=["warn", "warn"],
        s2_clear6_frac_train_space=[0.50, 0.82],
        s2_h_offshore_m=[-1.0, -0.2],
        s2_dh_dt_offshore_mh=[0.0, 0.0],
    )
    assert sel_warn_ok["zarr_idx"] == 1
    assert sel_warn_ok["fallback_reason"] == "allow_warn"
    assert sel_warn_ok["emergency_fallback"] is False

    with pytest.raises(RuntimeError, match="clear6 floor"):
        select_s2_ref_eval_scene(
            s2_split_ids=[0, 0],
            s2_qc_tiers_train_space=["warn", "warn"],
            s2_clear6_frac_train_space=[0.50, 0.0],
            s2_h_offshore_m=[-0.2, -1.0],
            s2_dh_dt_offshore_mh=[0.0, 0.0],
        )

    with pytest.raises(ValueError, match="Invalid site_name"):
        build_site_dataset(
            site_name=str((Path("data/processed_sar") / "gaoqiao_shankou").resolve()),
            raw_site_dir=tmp_path / "dummy_raw",
            out_site_dir=tmp_path / "safe_out",
            config={"write_s2_refl": True},
        )

    fx = _build_ms_two_site_fixture(tmp_path)
    proc_root = fx["proc_root"]
    sdir = proc_root / "site_a"
    sp_info = json.loads((sdir / "splits_and_coverage.json").read_text(encoding="utf-8"))
    zroot = zarr.open_group(str(sdir / "site_a.zarr"), mode="r")

    assert zroot.attrs["schema_version"] == "tdt_ms_v1"
    ref_info = sp_info["s2_ref_eval"]
    ref_idx = int(ref_info["zarr_idx"])
    ref_scene_id = str(ref_info["scene_id"])
    assert int(zroot.attrs["s2_ref_eval_idx"]) == ref_idx

    refl_ref = np.asarray(zroot["s2"]["refl_int16"][ref_idx], dtype=np.int16)
    wm_ref = np.asarray(zroot["s2"]["s2_water_mask"][ref_idx], dtype=np.uint8)
    cc = np.asarray(zroot["static"]["coastal_conn"][:], dtype=bool)
    _refl_f, s2_valid = decode_s2_refl_and_valid(refl_ref, sentinel=S2_REFL_NODATA_INT16)

    pond_mask = (~cc) & (wm_ref == IGNORE_INDEX)
    assert pond_mask.any()
    pond_interior = np.zeros_like(cc)
    pond_interior[30:100, 121:129] = True
    assert bool((wm_ref[pond_interior] == IGNORE_INDEX).all())
    assert bool(s2_valid[pond_interior].all()), "s2_valid leaked coastal_conn/s2_water_mask!"

    for tide_mode in ("effective", "offshore"):
        for qc_f in ("usable", "clean_only"):
            for sp_name, dtable in sp_info["donor_matching"][tide_mode][qc_f].items():
                for m in dtable["matches"]:
                    assert int(m["donor_s2_zarr_idx"]) != ref_idx, (
                        f"Reserved ref_eval_s2_idx leaked into donor {tide_mode}/{qc_f}/{sp_name}"
                    )
                    assert str(m["donor_scene_id"]) != ref_scene_id

    assert ref_info["qc_tier_train_space"] in ("clean", "warn")
    assert float(ref_info["clear6_frac_train_space"]) >= 0.80
    assert math.isfinite(float(ref_info["h_offshore_m"]))
    assert math.isfinite(float(ref_info["dh_dt_offshore_mh"]))

    s2_split_id = np.asarray(zroot["s2"]["split_id"][:], dtype=np.int8)
    s2_tiers_tr = list(zroot["s2"].attrs["qc_tiers_train_space"])
    n_train_usable_all = sum(
        1 for j in range(len(s2_split_id))
        if int(s2_split_id[j]) == 0 and s2_tiers_tr[j] in ("clean", "warn")
    )
    assert int(zroot["s2"]["split_id"][ref_idx]) == 0
    max_train_clear = int(np.max(np.asarray(zroot["labels"]["train"]["hydro_n_clear"][:])))
    assert max_train_clear <= n_train_usable_all - 1
    assert sp_info["label_summaries"]["train"]["n_scenes"] <= n_train_usable_all - 1
    assert sp_info["label_summaries"]["loso_all"]["n_scenes"] < int(len(s2_split_id))

    st_a = load_site_train_stats(sdir)
    assert st_a["s2_refl_mean"].shape == (6,)
    assert st_a["s2_refl_std"].shape == (6,)
    assert np.all(np.isfinite(st_a["s2_refl_mean"]))
    assert np.all(st_a["s2_refl_std"] >= 1e-4)
    assert np.all(st_a["s2_refl_count"] > 0)
    train_space_mask = np.asarray(zroot["static"]["spatial_split_safe"][:], dtype=np.int8) == 0
    assert int(st_a["s2_refl_count"][0]) <= int(train_space_mask.sum()) * (n_train_usable_all - 1)

    st_pool = compute_pooled_train_stats(proc_root, ["site_a", "site_b"])
    st_b = load_site_train_stats(proc_root / "site_b")
    expected_mean = (st_a["s2_refl_sum"] + st_b["s2_refl_sum"]) / (
        st_a["s2_refl_count"] + st_b["s2_refl_count"]
    )
    assert np.allclose(st_pool["s2_refl_mean"], expected_mean.astype(np.float32), atol=1e-5)

def test_ms_dataset_cache_policies_drop_and_loso_lag_sensitivity(tmp_path: Path) -> None:
    fx = _build_ms_two_site_fixture(tmp_path)
    proc_root = fx["proc_root"]
    shared_cache = SiteArrayCache()

    ds_eval_no_s2 = TidalInundationDataset(
        proc_root, ["site_a"], split="test_spatial", mode="single_frame",
        include_s2_ref=False, cache_in_memory=True, shared_cache=shared_cache,
    )
    ds_eval_s2 = TidalInundationDataset(
        proc_root, ["site_a"], split="test_spatial", mode="single_frame",
        include_s2_ref=True, cache_in_memory=True, shared_cache=shared_cache,
    )
    assert len(shared_cache) == 2
    keys = list(shared_cache.keys())
    assert all(len(k) == 7 for k in keys)
    assert sorted(k[-1] for k in keys) == [False, True]

    s2_cache_entry = [shared_cache.get(k) for k in keys if k[-1] is True][0]
    assert s2_cache_entry is not None
    ref_idx = ds_eval_s2._site_handles["site_a"]["ref_eval_s2_idx"]
    assert list(s2_cache_entry["s2_refl_by_idx"].keys()) == [ref_idx]

    ds_tr_eval_only = TidalInundationDataset(
        proc_root, ["site_a"], split="train", mode="temporal_stack",
        temporal_stack_len=4, include_s2_ref=True, s2_ref_train_policy="eval_ref_only",
        seed=42,
    )
    for i in range(min(4, len(ds_tr_eval_only))):
        item = ds_tr_eval_only[i]
        assert int(item["meta"]["s2_ref_zarr_idx"]) == ref_idx
        assert bool(item["s2_present"].item()) is True

    ds_tr_pool = TidalInundationDataset(
        proc_root, ["site_a"], split="train", mode="temporal_stack",
        temporal_stack_len=4, include_s2_ref=True, s2_ref_train_policy="train_pool",
        s2_drop_prob=0.0, s2_cutout_prob=0.3, s2_jitter_prob=0.5, seed=42,
    )
    z_a = zarr.open_group(str(proc_root / "site_a" / "site_a.zarr"), mode="r")
    s2_mjd_a = np.asarray(z_a["s2"]["mjd"][:], dtype=np.float64)
    s2_ids_a = list(z_a["s2"].attrs["scene_ids"])
    for i in range(min(6, len(ds_tr_pool))):
        item = ds_tr_pool[i]
        matched_donors = [d for d in item["meta"]["donor_scene_ids"] if d is not None]
        if bool(item["s2_present"].item()):
            chosen_idx = int(item["meta"]["s2_ref_zarr_idx"])
            chosen_id = item["meta"]["s2_ref_scene_id"]
            assert chosen_id not in matched_donors
            for d_id in matched_donors:
                d_idx = s2_ids_a.index(d_id)
                assert abs(float(s2_mjd_a[chosen_idx]) - float(s2_mjd_a[d_idx])) >= 14.0 - 1e-6

    ds_tr_viol = TidalInundationDataset(
        proc_root, ["site_a"], split="train", mode="temporal_stack",
        temporal_stack_len=4, include_s2_ref=True, s2_ref_train_policy="train_pool",
        s2_drop_prob=0.0, seed=42,
    )
    hnd_v = ds_tr_viol._site_handles["site_a"]
    donor_mjd0 = float(hnd_v["s2_mjd_arr"][0])
    hnd_v["s2_mjd_arr"] = np.full_like(hnd_v["s2_mjd_arr"], donor_mjd0 + 1.0)
    found_matched_stack = False
    for i in range(len(ds_tr_viol)):
        item_v = ds_tr_viol[i]
        if any(d is not None for d in item_v["meta"]["donor_scene_ids"]):
            found_matched_stack = True
            assert bool(item_v["s2_present"].item()) is False
            assert bool(item_v["s2_tide_valid"].item()) is False
            assert torch.all(item_v["s2_ref"] == 0.0)
            assert torch.all(item_v["s2_valid"] == 0.0)
            assert torch.all(item_v["s2_tide_state"] == 0.0)
            assert item_v["meta"]["s2_ref_zarr_idx"] == -1
            assert item_v["meta"]["s2_ref_h_m"] is None
            break
    assert found_matched_stack, "Expected at least one train stack with a matched donor"

    import shutil as _shutil

    proc_missing_c6 = tmp_path / "proc_missing_c6"
    _shutil.copytree(proc_root / "site_a", proc_missing_c6 / "site_a")
    z_mc = zarr.open_group(str(proc_missing_c6 / "site_a" / "site_a.zarr"), mode="r+")
    if "clear6_frac_train_space" in z_mc["s2"].attrs:
        del z_mc["s2"].attrs["clear6_frac_train_space"]
    sp_mc_p = proc_missing_c6 / "site_a" / "splits_and_coverage.json"
    sp_mc = json.loads(sp_mc_p.read_text(encoding="utf-8"))
    sp_mc["temporal_split"].pop("s2_clear6_frac_train_space", None)
    sp_mc_p.write_text(json.dumps(sp_mc), encoding="utf-8")
    (proc_missing_c6 / "site_a" / "qc_manifest.json").unlink()
    with pytest.warns(UserWarning, match="clear6_frac_train_space"):
        ds_mc = TidalInundationDataset(
            proc_missing_c6, ["site_a"], split="train", mode="temporal_stack",
            temporal_stack_len=4, include_s2_ref=True, s2_ref_train_policy="train_pool",
        )
    assert ds_mc._site_handles["site_a"]["s2_ref_missing_c6_meta"] is True
    assert ds_mc._site_handles["site_a"]["s2_ref_pool"] == []

    ds_eval_drop = TidalInundationDataset(
        proc_root, ["site_a"], split="test_spatial", mode="single_frame",
        include_s2_ref=True, force_drop_s2=True,
    )
    drop_item = ds_eval_drop[0]
    assert bool(drop_item["s2_present"].item()) is False
    assert bool(drop_item["s2_tide_valid"].item()) is False
    assert torch.all(drop_item["s2_ref"] == 0.0)
    assert torch.all(drop_item["s2_valid"] == 0.0)
    assert drop_item["meta"]["s2_ref_h_m"] is None
    assert drop_item["meta"]["s2_ref_cohort_h_m"] is not None
    assert ds_eval_no_s2[0]["meta"]["s2_ref_cohort_h_m"] == drop_item["meta"]["s2_ref_cohort_h_m"]
    assert ds_eval_s2[0]["meta"]["s2_ref_cohort_h_m"] == drop_item["meta"]["s2_ref_cohort_h_m"]

    m_ms = build_model("tdt_ms_unified", pretrained=False)
    m_sar = build_model("tdt_ms_sar_only_tide", pretrained=False)
    res_dyn_ms = evaluate_dynamic_inundation(
        m_ms, create_tidal_dataloader(ds_eval_s2, batch_size=2), torch.device("cpu"), amp_enabled=False
    )
    res_dyn_fb = evaluate_dynamic_inundation(
        m_ms, create_tidal_dataloader(ds_eval_drop, batch_size=2), torch.device("cpu"), amp_enabled=False
    )
    res_dyn_sar = evaluate_dynamic_inundation(
        m_sar, create_tidal_dataloader(ds_eval_no_s2, batch_size=2), torch.device("cpu"), amp_enabled=False
    )
    sh_ms = res_dyn_ms["high_tide_shift_subset"]
    sh_fb = res_dyn_fb["high_tide_shift_subset"]
    sh_sar = res_dyn_sar["high_tide_shift_subset"]
    assert sh_ms["n_shift_frames"] > 0
    assert sh_ms["n_shift_frames"] == sh_fb["n_shift_frames"] == sh_sar["n_shift_frames"]
    assert (
        sh_ms["by_zone"]["C1_C2"]["n_px"]
        == sh_fb["by_zone"]["C1_C2"]["n_px"]
        == sh_sar["by_zone"]["C1_C2"]["n_px"]
    )
    assert sh_ms["by_zone"]["C1_C2"]["n_px"] > 0

    with pytest.raises(ValueError, match="loso_test"):
        TidalInundationDataset(
            proc_root, ["site_a"], split="test_spatial", mode="single_frame",
            allow_loso_lag_sensitivity=True,
        )
    st_src = load_site_train_stats(proc_root / "site_a")
    with pytest.raises(ValueError, match="use_offshore_tide"):
        TidalInundationDataset(
            proc_root, ["site_b"], split="loso_test", mode="single_frame",
            use_offshore_tide=False, stats=st_src, allow_loso_lag_sensitivity=True,
        )

    ds_loso_off = TidalInundationDataset(
        proc_root, ["site_b"], split="loso_test", mode="single_frame",
        use_offshore_tide=True, stats=st_src, include_s2_ref=True, allow_loso_lag_sensitivity=False,
    )
    ds_loso_lag = TidalInundationDataset(
        proc_root, ["site_b"], split="loso_test", mode="single_frame",
        use_offshore_tide=True, stats=st_src, include_s2_ref=True, allow_loso_lag_sensitivity=True,
    )
    assert ds_loso_off.tide_stats == ds_loso_lag.tide_stats
    assert ds_loso_off.get_donor_summary() == ds_loso_lag.get_donor_summary()
    item_off = ds_loso_off[0]
    item_lag = ds_loso_lag[0]
    assert torch.equal(item_off["inund_valid"], item_lag["inund_valid"])
    assert torch.equal(item_off["inund_target"], item_lag["inund_target"])
    assert item_off["meta"]["cohort_h_m"] == item_lag["meta"]["cohort_h_m"]
    assert item_off["meta"]["s2_ref_cohort_h_m"] == item_lag["meta"]["s2_ref_cohort_h_m"]
    assert not torch.allclose(item_off["h_eff_m"], item_lag["h_eff_m"])

    ds_mono_off = TidalInundationDataset(
        proc_root, ["site_b"], split="loso_test", mode="mono_pair",
        use_offshore_tide=True, stats=st_src, include_s2_ref=True,
        max_mono_pairs_per_patch=8, allow_loso_lag_sensitivity=False, seed=42,
    )
    ds_mono_lag = TidalInundationDataset(
        proc_root, ["site_b"], split="loso_test", mode="mono_pair",
        use_offshore_tide=True, stats=st_src, include_s2_ref=True,
        max_mono_pairs_per_patch=8, allow_loso_lag_sensitivity=True, seed=42,
    )
    assert len(ds_mono_off) > 0
    assert ds_mono_off.samples == ds_mono_lag.samples
    for idx_m in range(min(6, len(ds_mono_off))):
        mo, ml = ds_mono_off[idx_m], ds_mono_lag[idx_m]
        assert mo["meta"]["scene_ids"] == ml["meta"]["scene_ids"]
        assert bool(mo["mono_pair_valid"].item()) == bool(ml["mono_pair_valid"].item())
        assert bool(mo["mono_same_phase"].item()) == bool(ml["mono_same_phase"].item())

    sw_off = evaluate_monotonicity_and_tide_sweep(
        m_ms,
        create_tidal_dataloader(ds_mono_off, batch_size=2),
        create_tidal_dataloader(ds_loso_off, batch_size=2),
        torch.device("cpu"),
        tide_stats=ds_loso_off.tide_stats,
        astro_ref_by_site=ds_loso_off.get_astro_ref_by_site(),
        max_sweep_patches_per_site=2,
        amp_enabled=False,
    )
    sw_lag = evaluate_monotonicity_and_tide_sweep(
        m_ms,
        create_tidal_dataloader(ds_mono_lag, batch_size=2),
        create_tidal_dataloader(ds_loso_lag, batch_size=2),
        torch.device("cpu"),
        tide_stats=ds_loso_lag.tide_stats,
        astro_ref_by_site=ds_loso_lag.get_astro_ref_by_site(),
        max_sweep_patches_per_site=2,
        amp_enabled=False,
    )
    assert sw_off["tide_sweep"]["sweep_scene_ids_by_site"] == sw_lag["tide_sweep"]["sweep_scene_ids_by_site"]
    assert sw_off["real_pairs"]["all"]["n_px"] == sw_lag["real_pairs"]["all"]["n_px"]
    assert sw_off["real_pairs"]["same_phase"]["n_px"] == sw_lag["real_pairs"]["same_phase"]["n_px"]

@pytest.mark.parametrize(
    "model_name",
    ["tdt_ms_unified", "s2_ref_only_unet", "unet_r18_ms_concat"],
)
def test_ms_models_forward_inund_only_and_pair_consistency(model_name: str) -> None:
    torch.manual_seed(7)
    dev = resolve_device(prefer="auto", allow_cpu=True)
    model = build_model(model_name, pretrained=False).to(dev)
    model.eval()

    b, t, h, w = 2, 3, 64, 64
    s1 = torch.randn((b, t, 2, h, w), device=dev)
    tide = torch.randn((b, t, 5), device=dev)
    frame_valid = torch.tensor([[True, True, False], [True, False, False]], dtype=torch.bool, device=dev)
    tide_valid = frame_valid.clone()
    s2_ref = torch.randn((b, 6, h, w), device=dev)
    s2_valid = torch.ones((b, 1, h, w), device=dev)
    s2_tide = torch.randn((b, 5), device=dev)
    s2_tide_valid = torch.tensor([True, False], dtype=torch.bool, device=dev)
    s2_present = torch.tensor([True, False], dtype=torch.bool, device=dev)

    amp_modes = (False, True) if dev.type in ("cuda", "xpu") else (False,)
    for use_amp in amp_modes:
        tol = 2e-2 if use_amp else 1e-5
        with torch.no_grad(), autocast_context(dev, enabled=use_amp):
            enc_dtypes: List[torch.dtype] = []
            hook_h = None
            if model_name == "s2_ref_only_unet":
                hook_h = model.s2_backbone.register_forward_hook(
                    lambda _m, _inp, out: enc_dtypes.append(out[0].dtype)
                )
            try:
                out_full = model(
                    s1, tide, frame_valid=frame_valid, tide_valid=tide_valid,
                    s2_ref=s2_ref, s2_valid=s2_valid, s2_tide_state=s2_tide,
                    s2_tide_valid=s2_tide_valid, s2_present=s2_present,
                )
            finally:
                if hook_h is not None:
                    hook_h.remove()
            if model_name == "s2_ref_only_unet":
                assert enc_dtypes == [torch.float32]
            inund_only = model.forward_inund_only(
                s1, tide, frame_valid=frame_valid, tide_valid=tide_valid,
                s2_ref=s2_ref, s2_valid=s2_valid, s2_tide_state=s2_tide,
                s2_tide_valid=s2_tide_valid, s2_present=s2_present,
            )
            assert torch.allclose(out_full["inund_logits"], inund_only, atol=tol)
            assert torch.all(out_full["inund_logits"][0, 2] == 0.0)
            assert torch.all(out_full["inund_logits"][1, 1:] == 0.0)

            valid_coords = frame_valid.nonzero(as_tuple=False)
            b_idx = valid_coords[:, 0]
            t_idx = valid_coords[:, 1]
            s1_g = s1[b_idx, t_idx]
            tide_g = tide[b_idx, t_idx]
            z_g_lo, z_g_hi = model.forward_inund_pair_fixed_image(
                s1_g,
                tide_g,
                tide_g + 0.8,
                s2_ref=s2_ref.index_select(0, b_idx),
                s2_valid=s2_valid.index_select(0, b_idx),
                s2_tide_state=s2_tide.index_select(0, b_idx),
                s2_tide_valid=s2_tide_valid.index_select(0, b_idx),
                s2_present=s2_present.index_select(0, b_idx),
            )
            stack_g = out_full["inund_logits"][b_idx, t_idx]
            stack_tol = 1e-4 if model_name == "s2_ref_only_unet" else tol
            assert torch.allclose(z_g_lo, stack_g, atol=stack_tol)
            if model_name == "s2_ref_only_unet":
                assert torch.allclose(z_g_hi, stack_g, atol=1e-4)

            s1_1f = s1[:, 0]
            t_lo = tide[:, 0]
            t_hi = tide[:, 0] + 0.8
            z_lo, z_hi = model.forward_inund_pair_fixed_image(
                s1_1f, t_lo, t_hi,
                s2_ref=s2_ref, s2_valid=s2_valid, s2_tide_state=s2_tide,
                s2_tide_valid=s2_tide_valid, s2_present=s2_present,
            )
            ref_lo = model.forward_inund_only(
                s1_1f.unsqueeze(1), t_lo.unsqueeze(1),
                s2_ref=s2_ref, s2_valid=s2_valid, s2_tide_state=s2_tide,
                s2_tide_valid=s2_tide_valid, s2_present=s2_present,
            ).squeeze(1)
            ref_hi = model.forward_inund_only(
                s1_1f.unsqueeze(1), t_hi.unsqueeze(1),
                s2_ref=s2_ref, s2_valid=s2_valid, s2_tide_state=s2_tide,
                s2_tide_valid=s2_tide_valid, s2_present=s2_present,
            ).squeeze(1)
            assert torch.allclose(z_lo, ref_lo, atol=stack_tol)
            assert torch.allclose(z_hi, ref_hi, atol=stack_tol)

def test_unified_bf16_bit_exact_fallback_static_invariance_and_invalid_tide_delta_h() -> None:
    torch.manual_seed(11)
    model = UnifiedTDTNet(use_s2=True, use_tide=True, film_scope="decoder_inund_only", pretrained=False)
    model.eval()

    b, t, h, w = 2, 2, 64, 64
    s1 = torch.randn((b, t, 2, h, w))
    tide_a = torch.randn((b, t, 5))
    tide_b = tide_a + 1.5
    s2_ref_noise = torch.randn((b, 6, h, w)) * 100.0
    s2_valid_zero = torch.zeros((b, 1, h, w))
    s2_pres_false = torch.zeros((b,), dtype=torch.bool)
    s2_tide = torch.full((b, 5), 2.5)
    s2_tv_true = torch.ones((b,), dtype=torch.bool)

    for use_bf16 in (False, True):
        with torch.no_grad():
            ctx = torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16)
            with ctx:
                out_none = model(s1, tide_a)
                out_drop = model(
                    s1, tide_a,
                    s2_ref=s2_ref_noise, s2_valid=s2_valid_zero,
                    s2_tide_state=s2_tide, s2_tide_valid=s2_tv_true, s2_present=s2_pres_false,
                )
        for key in ("inund_logits", "zone_logits", "hydro_logits"):
            assert torch.equal(out_none[key], out_drop[key]), f"Bit-exact failed for {key} (bf16={use_bf16})"

    s2_ref = torch.randn((b, 6, h, w))
    s2_valid = torch.ones((b, 1, h, w))
    s2_pres = torch.ones((b,), dtype=torch.bool)
    with torch.no_grad():
        out_ta = model(
            s1, tide_a, s2_ref=s2_ref, s2_valid=s2_valid,
            s2_tide_state=s2_tide, s2_tide_valid=s2_tv_true, s2_present=s2_pres,
        )
        out_tb = model(
            s1, tide_b, s2_ref=s2_ref, s2_valid=s2_valid,
            s2_tide_state=s2_tide, s2_tide_valid=s2_tv_true, s2_present=s2_pres,
        )
    assert torch.allclose(out_ta["zone_logits"], out_tb["zone_logits"], atol=1e-6)
    assert torch.allclose(out_ta["hydro_logits"], out_tb["hydro_logits"], atol=1e-6)
    assert not torch.allclose(out_ta["inund_logits"], out_tb["inund_logits"], atol=1e-6)

    tide_clean_v = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0], [1.2, 0.1, 0.0, 0.5, 0.5], [1.2, 0.1, 0.0, 0.5, 0.5]])
    tv_v = torch.tensor([False, True, True], dtype=torch.bool)
    s2_tide_clean = torch.tensor([[2.5, 0.0, 0.0, 0.5, 0.5], [0.2, 0.0, 0.0, 0.5, 0.5], [0.2, 0.0, 0.0, 0.5, 0.5]])
    s2_tv = torch.tensor([True, True, False], dtype=torch.bool)
    s2_pres_b = torch.tensor([True, True, True], dtype=torch.bool)
    batch_idx = torch.tensor([0, 1, 2], dtype=torch.long)
    cond_7d = build_relative_tide_cond(tide_clean_v, tv_v, s2_tide_clean, s2_tv, s2_pres_b, batch_idx)
    assert float(cond_7d[0, 5].item()) == 0.0, "Fabricated -h_ref_norm on tide_valid=False!"
    assert math.isclose(float(cond_7d[1, 5].item()), 1.0, abs_tol=1e-6)
    assert float(cond_7d[1, 6].item()) == 1.0
    assert float(cond_7d[2, 5].item()) == 0.0, "Invalid s2_tv must zero delta_h_norm!"
    assert float(cond_7d[2, 6].item()) == 0.0, "Invalid s2_tv with pres=True must zero 7th presence flag!"

    loss_w1 = MultiTaskTidalLoss(lambda_inund=0.0, lambda_zone=0.0, lambda_hydro=1.0, hydro_intertidal_weight=1.0)
    loss_w25 = MultiTaskTidalLoss(lambda_inund=0.0, lambda_zone=0.0, lambda_hydro=1.0, hydro_intertidal_weight=2.5)
    batch_const = {
        "inund_valid": torch.zeros((1, 1, 4, 4), dtype=torch.bool),
        "inund_target": torch.zeros((1, 1, 4, 4)),
        "frame_valid": torch.ones((1, 1), dtype=torch.bool),
        "zone_target": torch.tensor([[[0, 1, 2, 3], [1, 2, 3, 4], [0, 1, 2, 4], [3, 4, 0, 1]]], dtype=torch.long),
        "zone_valid": torch.ones((1, 4, 4), dtype=torch.bool),
        "hydro_obs_valid": torch.ones((1, 4, 4), dtype=torch.bool),
        "hydro_obs_target": torch.full((1, 4, 4), 0.2),
    }
    outputs_const = {
        "inund_logits": torch.zeros((1, 1, 4, 4)),
        "zone_logits": torch.zeros((1, 5, 4, 4)),
        "hydro_logits": torch.zeros((1, 1, 4, 4)),
        "tide_pred": torch.zeros((1, 1)),
    }
    l1, _ = loss_w1(outputs_const, batch_const)
    l25, _ = loss_w25(outputs_const, batch_const)
    assert torch.allclose(l1, l25, atol=1e-6)

    hydro_tgt_inter = torch.full((1, 4, 4), 0.5)
    c12 = (batch_const["zone_target"] == 1) | (batch_const["zone_target"] == 2)
    hydro_tgt_inter[c12] = 0.0
    batch_inter = dict(batch_const, hydro_obs_target=hydro_tgt_inter)
    l1_i, _ = loss_w1(outputs_const, batch_inter)
    l25_i, _ = loss_w25(outputs_const, batch_inter)
    assert float(l25_i.item()) > float(l1_i.item())

class _EchoTideAndS2Model(nn.Module):

    def __init__(self, *, use_tide: bool = True, use_s2: bool = True, static_const: bool = False) -> None:
        super().__init__()
        self.supports_zone = True
        self.uses_tide_conditioning = bool(use_tide)
        self.supports_s2_ref = bool(use_s2)
        self.supports_s2_fallback = bool(use_s2)
        self.static_const = bool(static_const)
        self.received_s2_present: List[bool] = []
        self.received_tide_h: List[float] = []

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
        if s2_present is not None:
            self.received_s2_present.extend(bool(x) for x in s2_present.detach().cpu().tolist())
        self.received_tide_h.extend(float(x) for x in tide_state[:, :, 0].detach().cpu().reshape(-1).tolist())

        if self.static_const:
            inund = torch.zeros((b, t, h, w), device=s1.device, dtype=torch.float32)
        else:
            t_term = tide_state[:, :, 0].view(b, t, 1, 1).expand(b, t, h, w) if self.uses_tide_conditioning else 0.0
            s2_term = (
                s2_ref[:, 0].unsqueeze(1).expand(b, t, h, w) * s2_present.float().view(b, 1, 1, 1)
                if (self.supports_s2_ref and s2_ref is not None and s2_present is not None)
                else 0.0
            )
            inund = (2.0 * t_term + 0.5 * s2_term).float()

        return {
            "inund_logits": inund,
            "zone_logits": torch.zeros((b, 5, h, w), device=s1.device, dtype=torch.float32),
            "hydro_logits": torch.zeros((b, 1, h, w), device=s1.device, dtype=torch.float32),
            "tide_pred": torch.zeros((b, t), device=s1.device, dtype=torch.float32),
            "temporal_weights": torch.ones((b, t), device=s1.device, dtype=torch.float32) / max(t, 1),
        }

    def forward_inund_only(self, s1, tide_state, frame_valid=None, tide_valid=None, **kwargs):
        return self.forward(s1, tide_state, frame_valid=frame_valid, tide_valid=tide_valid, **kwargs)["inund_logits"]

def test_eval_metrics_within_pixel_shift_and_interventions() -> None:
    p_sep = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
    y_sep = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    m_sep = _compute_binary_prob_metrics(p_sep, y_sep)
    assert math.isclose(m_sep["pr_auc"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_sep["roc_auc"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_sep["best_iou"], 1.0, abs_tol=1e-6)
    assert 0.25 <= m_sep["best_thr"] <= 0.80
    assert m_sep["best_iou_is_test_oracle"] is True
    assert m_sep["best_iou_grid_points"] == 19
    assert m_sep["auc_n_eval_px"] == 4

    m_single = _compute_binary_prob_metrics(p_sep, np.zeros_like(y_sep))
    assert m_single["pr_auc"] is None
    assert m_single["roc_auc"] is None
    assert m_single["auc_n_eval_px"] == 0

    rng = np.random.default_rng(7)
    p_big = rng.uniform(0.0, 1.0, size=210_000).astype(np.float32)
    y_big = (p_big > 0.5).astype(np.float32)
    m_big1 = _compute_binary_prob_metrics(p_big, y_big)
    m_big2 = _compute_binary_prob_metrics(p_big, y_big)
    assert m_big1["pr_auc"] == m_big2["pr_auc"]
    assert m_big1["pr_auc"] > 0.99
    assert m_big1["auc_n_eval_px"] == 200_000

    tide_stats = {"h_mean": 0.0, "h_std": 1.0, "dh_dt_std": 0.5, "p05": -1.0, "p95": 1.0}
    astro_ref = {"s0": {"p05": -1.0, "p95": 1.0, "h_mid": 0.0}}

    def _make_batch(
        patch_yx: Tuple[int, int],
        scene_id: str,
        donor_id: str,
        h_val: float,
        wet_val: float,
        s2_ref_h: float = -0.8,
    ) -> Dict[str, Any]:
        ts, _ = encode_tide_state(
            np.array([h_val], dtype=np.float64),
            np.array([0.1], dtype=np.float64),
            h_mean=0.0, h_std=1.0, dh_dt_std=0.5, p05=-1.0, p95=1.0,
        )
        s2_ts, _ = encode_tide_state(
            np.array([s2_ref_h], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            h_mean=0.0, h_std=1.0, dh_dt_std=0.5, p05=-1.0, p95=1.0,
        )
        zone = torch.tensor([[[1, 1, 2, 2]] * 4], dtype=torch.long)
        return {
            "s1": torch.zeros((1, 1, 2, 4, 4)),
            "s1_valid": torch.ones((1, 1, 4, 4), dtype=torch.bool),
            "tide_state": torch.from_numpy(ts).unsqueeze(0),
            "h_eff_m": torch.tensor([[h_val]], dtype=torch.float32),
            "dh_dt_mh": torch.tensor([[0.1]], dtype=torch.float32),
            "tide_valid": torch.ones((1, 1), dtype=torch.bool),
            "frame_valid": torch.ones((1, 1), dtype=torch.bool),
            "inund_target": torch.full((1, 1, 4, 4), wet_val, dtype=torch.float32),
            "inund_valid": torch.ones((1, 1, 4, 4), dtype=torch.bool),
            "zone_target": zone,
            "zone_valid": torch.ones((1, 4, 4), dtype=torch.bool),
            "hydro_obs_target": torch.full((1, 4, 4), 0.4, dtype=torch.float32),
            "hydro_obs_valid": torch.ones((1, 4, 4), dtype=torch.bool),
            "coastal_conn": torch.ones((1, 4, 4), dtype=torch.bool),
            "astro_p05_m": torch.tensor([-1.0], dtype=torch.float32),
            "astro_p95_m": torch.tensor([1.0], dtype=torch.float32),
            "s2_ref": torch.ones((1, 6, 4, 4), dtype=torch.float32),
            "s2_valid": torch.ones((1, 1, 4, 4), dtype=torch.float32),
            "s2_tide_state": torch.from_numpy(s2_ts),
            "s2_tide_valid": torch.tensor([True], dtype=torch.bool),
            "s2_present": torch.tensor([True], dtype=torch.bool),
            "meta": [{
                "site": "s0",
                "patch_yx": patch_yx,
                "scene_ids": [scene_id],
                "donor_scene_ids": [donor_id],
                "s2_ref_h_m": s2_ref_h,
            }],
        }

    batches_overlap = [
        _make_batch((0, 0), "sc_lo", "D0", -0.8, 0.0),
        _make_batch((0, 2), "sc_lo", "D0", -0.8, 0.0),
        _make_batch((0, 0), "sc_same_donor", "D0", 0.2, 1.0),
        _make_batch((0, 0), "sc_hi", "D1", 0.8, 1.0),
        _make_batch((0, 2), "sc_hi", "D1", 0.8, 1.0),
    ]
    res_ov = evaluate_dynamic_inundation(
        _EchoTideAndS2Model(use_tide=True, use_s2=True, static_const=False),
        batches_overlap,
        torch.device("cpu"),
        amp_enabled=False,
    )
    assert res_ov["within_pixel"]["C1_C2"]["n_dyn_px"] == 24
    assert res_ov["within_pixel"]["C1_C2"]["n_wet_dry_pairs"] == 24

    dev_real = resolve_device(prefer="auto", allow_cpu=True)
    m_s2_real = S2RefOnlyUNetBaseline(pretrained=False).to(dev_real)
    assert m_s2_real.is_static_only is True
    m_s2_real.eval()

    def _make_s2_static_batch(bsz: int, scene_ids_b: List[str], donor_ids_b: List[str], wet_vals_b: List[float]) -> Dict[str, Any]:
        torch.manual_seed(99)
        s2_fixed = torch.randn((1, 6, 32, 32)).expand(bsz, -1, -1, -1).clone()
        return {
            "s1": torch.randn((bsz, 1, 2, 32, 32)),
            "s1_valid": torch.ones((bsz, 1, 32, 32), dtype=torch.bool),
            "tide_state": torch.zeros((bsz, 1, 5)),
            "h_eff_m": torch.zeros((bsz, 1)),
            "dh_dt_mh": torch.zeros((bsz, 1)),
            "tide_valid": torch.ones((bsz, 1), dtype=torch.bool),
            "frame_valid": torch.ones((bsz, 1), dtype=torch.bool),
            "inund_target": torch.stack([torch.full((1, 32, 32), wv) for wv in wet_vals_b], dim=0),
            "inund_valid": torch.ones((bsz, 1, 32, 32), dtype=torch.bool),
            "zone_target": torch.ones((bsz, 32, 32), dtype=torch.long),
            "zone_valid": torch.ones((bsz, 32, 32), dtype=torch.bool),
            "coastal_conn": torch.ones((bsz, 32, 32), dtype=torch.bool),
            "s2_ref": s2_fixed,
            "s2_valid": torch.ones((bsz, 1, 32, 32)),
            "s2_tide_state": torch.zeros((bsz, 5)),
            "s2_tide_valid": torch.ones((bsz,), dtype=torch.bool),
            "s2_present": torch.ones((bsz,), dtype=torch.bool),
            "meta": [
                {
                    "site": "s0",
                    "patch_yx": (0, 0),
                    "scene_ids": [scene_ids_b[k]],
                    "donor_scene_ids": [donor_ids_b[k]],
                    "s2_ref_cohort_h_m": -0.8,
                    "cohort_h_m": [0.0],
                }
                for k in range(bsz)
            ],
        }

    s2_diff_bs_loader = [
        _make_s2_static_batch(1, ["sc0"], ["D0"], [0.0]),
        _make_s2_static_batch(3, ["sc1", "sc2", "sc3"], ["D1", "D1", "D0"], [1.0, 1.0, 0.0]),
    ]
    res_s2_bs = evaluate_dynamic_inundation(m_s2_real, s2_diff_bs_loader, dev_real, amp_enabled=True)
    assert res_s2_bs["within_pixel"]["C1_C2"]["n_wet_dry_pairs"] > 0
    assert res_s2_bs["within_pixel"]["C1_C2"]["temporal_concordance"] == 0.5

    batches = [
        _make_batch((0, 0), "sc_lo", "D0", -0.8, 0.0),
        _make_batch((0, 0), "sc_lo", "D0", -0.8, 0.0),
        _make_batch((0, 0), "sc_same_donor", "D0", 0.2, 1.0),
        _make_batch((0, 0), "sc_hi", "D1", 0.8, 1.0),
    ]
    dev = torch.device("cpu")

    m_dyn = _EchoTideAndS2Model(use_tide=True, use_s2=True, static_const=False)
    res_dyn = evaluate_dynamic_inundation(m_dyn, batches, dev, amp_enabled=False)
    assert "C1_C2" in res_dyn["by_zone"]
    assert "C1_C2" in res_dyn["per_site"]["s0"]["by_zone"]
    wp_c12 = res_dyn["within_pixel"]["C1_C2"]
    assert wp_c12["n_dyn_px"] == 16
    assert wp_c12["n_wet_dry_pairs"] == 16
    assert wp_c12["n_unique_donors_used"] == 2
    assert math.isclose(wp_c12["temporal_concordance"], 1.0, abs_tol=1e-6)
    assert math.isclose(wp_c12["oracle_tide_concordance"], 1.0, abs_tol=1e-6)
    assert wp_c12["mean_dp_wet_minus_dry"] > 0.0

    shift = res_dyn["high_tide_shift_subset"]
    assert shift["n_shift_frames"] == 2
    assert shift["by_zone"]["C1_C2"]["n_px"] == 32

    m_static = _EchoTideAndS2Model(use_tide=False, use_s2=True, static_const=True)
    res_static = evaluate_dynamic_inundation(m_static, batches, dev, amp_enabled=False)
    assert math.isclose(res_static["within_pixel"]["C1_C2"]["temporal_concordance"], 0.5, abs_tol=1e-9)
    res_nodonor = evaluate_dynamic_inundation(m_static, batches[:3], dev, amp_enabled=False)
    assert res_nodonor["within_pixel"]["C1_C2"]["temporal_concordance"] is None
    assert res_nodonor["within_pixel"]["C1_C2"]["n_wet_dry_pairs"] == 0

    res_st = evaluate_static_tasks(m_dyn, [batches[0]], dev, amp_enabled=False)
    for k in ("global", "mangrove_C2_C3", "intertidal_flat_C1", "pioneer_mangrove_C2", "intertidal_C1_C2"):
        assert k in res_st["hydro"]
    assert res_st["hydro"]["pioneer_mangrove_C2"]["n_px"] == 8
    assert res_st["hydro"]["intertidal_C1_C2"]["n_px"] == 16

    res_int = evaluate_causal_tide_interventions(
        m_dyn, batches, dev, tide_stats=tide_stats, astro_ref_by_site=astro_ref, amp_enabled=False
    )
    assert math.isclose(res_int["const_mid"]["within_pixel"]["C1_C2"]["temporal_concordance"], 0.5, abs_tol=1e-6)
    assert math.isclose(res_int["reversed"]["within_pixel"]["C1_C2"]["temporal_concordance"], 0.0, abs_tol=1e-6)

    m_probe_sw = _EchoTideAndS2Model(use_tide=True, use_s2=True, static_const=False)
    evaluate_monotonicity_and_tide_sweep(
        m_probe_sw, None, [batches[0]], dev,
        tide_stats=tide_stats, astro_ref_by_site=astro_ref, amp_enabled=False,
    )
    assert len(m_probe_sw.received_s2_present) == 3 and all(m_probe_sw.received_s2_present)

    m_probe_gd = _EchoTideAndS2Model(use_tide=True, use_s2=True, static_const=False)
    gd_res = evaluate_val_supported_tide_guard(
        m_probe_gd, [batches[0]], dev,
        tide_stats=tide_stats, astro_ref_by_site=astro_ref,
        tide_support_by_site={"s0": [(-1.0, 0.1), (0.0, 0.1), (1.0, 0.1)]},
        amp_enabled=False,
    )
    assert gd_res["passed"] is True
    assert len(m_probe_gd.received_s2_present) == 3 and all(m_probe_gd.received_s2_present)

def test_train_e2e_unified_realmono_s2only_and_loso(tmp_path: Path) -> None:
    fx = _build_ms_two_site_fixture(tmp_path)
    proc_root, runs_root = fx["proc_root"], fx["runs_root"]

    assert len(ALL_DEEP_MODEL_NAMES) == 19
    assert len(MULTISOURCE_DEEP_MODEL_NAMES) == 6

    cfg_u = _make_ms_train_cfg(proc_root, runs_root, model_name="tdt_ms_unified", protocol="pooled")
    cfg_u["eval"]["val_tide_guard_enabled"] = True
    m_u = run_experiment(cfg_u, exp_name="ms_unified", allow_cpu=True)

    assert m_u["schema_version"] == "tdt_ms_v1"
    assert m_u["supports_s2_ref"] is True
    assert m_u["supports_s2_fallback"] is True
    assert m_u["n_params"] > 10_000_000
    assert m_u["s2_refl_stats"] is not None
    assert m_u["val_tide_guard_active"] is True
    assert m_u["val_tide_guard"]["guard_mode"] == "dual_mode"
    assert "multisource" in m_u["val_tide_guard"]
    assert "sar_only_fallback" in m_u["val_tide_guard"]

    assert set(m_u["eval_splits"].keys()) == {"test_spatial", "test_double"}
    assert set(m_u["eval_splits_s2_fallback"].keys()) == {"test_spatial", "test_double"}
    assert m_u["eval_splits_s2_fallback"]["test_spatial"]["force_drop_s2"] is True
    assert set(m_u["eval_causal_tide_interventions"].keys()) == {"test_spatial", "test_double"}
    assert "const_mid" in m_u["eval_causal_tide_interventions"]["test_spatial"]
    assert "reversed" in m_u["eval_causal_tide_interventions"]["test_spatial"]

    rdir_u = Path(m_u["run_dir"])
    ckpt_u = torch.load(rdir_u / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt_u["n_params"] == m_u["n_params"]
    assert ckpt_u["supports_s2_ref"] is True
    assert ckpt_u["supports_s2_fallback"] is True
    assert ckpt_u["s2_ref_train_policy"] == "train_pool"
    assert "s2_refl_mean" in ckpt_u["stats"]
    raw_json = (rdir_u / "metrics.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json

    cfg_rm = _make_ms_train_cfg(
        proc_root, runs_root, model_name="tdt_ms_sar_only_no_tide", protocol="single_site", sites=["site_a"]
    )
    cfg_rm["loss"]["lambda_mono_real"] = 0.10
    cfg_rm["loss"]["lambda_mono"] = 0.10
    cfg_rm["loss"]["lambda_mono_cf"] = 0.0
    cfg_rm["eval"]["val_tide_guard_enabled"] = True
    m_rm = run_experiment(cfg_rm, exp_name="ms_sar_notide_realmono", allow_cpu=True)
    assert m_rm["uses_tide_conditioning"] is False
    assert m_rm["val_tide_guard_active"] is False
    assert m_rm["eval_splits_s2_fallback"] is None
    assert m_rm["eval_causal_tide_interventions"] is None
    hist_rm = json.loads((Path(m_rm["run_dir"]) / "history.json").read_text(encoding="utf-8"))
    assert hist_rm[0]["train_loss"]["eff_lambda_mono_real"] > 0.0
    assert hist_rm[0]["train_loss"]["cf_eligible"] == 0.0

    cfg_s2 = _make_ms_train_cfg(
        proc_root, runs_root, model_name="s2_ref_only_unet", protocol="single_site", sites=["site_a"]
    )
    m_s2 = run_experiment(cfg_s2, exp_name="ms_s2_only", allow_cpu=True)
    assert m_s2["supports_s2_ref"] is True
    assert m_s2["supports_s2_fallback"] is False
    assert m_s2["eval_splits_s2_fallback"] is None
    assert m_s2["eval_causal_tide_interventions"] is None
    wp_s2 = m_s2["eval_splits"]["test_spatial"]["dynamic"]["within_pixel"]["C1_C2"]
    if wp_s2["n_wet_dry_pairs"] > 0:
        assert math.isclose(wp_s2["temporal_concordance"], 0.5, abs_tol=1e-9)
    else:
        assert wp_s2["temporal_concordance"] is None

    cfg_loso = _make_ms_train_cfg(
        proc_root, runs_root, model_name="tdt_ms_unified",
        protocol="loso", sites=["site_a", "site_b"], target_site="site_b",
    )
    m_loso = run_experiment(cfg_loso, exp_name="ms_loso_unified", allow_cpu=True)
    assert "loso_test" in m_loso["eval_splits"]
    assert "loso_test" in m_loso["eval_splits_s2_fallback"]
    assert "loso_test" in m_loso["eval_causal_tide_interventions"]
    lag_diag = m_loso["eval_splits_diagnostic"]["loso_oracle_lag_sensitivity"]
    assert lag_diag["target_lag_informed_diagnostic"] is True
    assert lag_diag["allow_loso_lag_sensitivity"] is True
    assert (
        lag_diag["dynamic"]["donor_summary"]
        == m_loso["eval_splits"]["loso_test"]["dynamic"]["donor_summary"]
    )

def test_deseasonalized_partial_radar_tide_slope_math_and_gate() -> None:
    res_short = compute_deseasonalized_radar_tide_slope(
        mjd_vals=np.linspace(59600.0, 59900.0, 9),
        h_vals=np.linspace(-1.0, 1.0, 9),
        vv_vals=np.linspace(-10.0, -12.0, 9),
        vh_vals=np.linspace(-15.0, -17.0, 9),
    )
    assert res_short["status"] == "insufficient_frames"
    assert res_short["n_frames"] == 9
    assert res_short["vv_slope_db_per_m"] is None
    assert res_short["vh_slope_db_per_m"] is None

    rng = np.random.default_rng(2026)
    n_f = 30
    mjd = np.linspace(59580.0, 60300.0, n_f)
    from src.eval.canopy_boundary_diag import _mjd_to_doy

    doy = _mjd_to_doy(mjd)
    ang1 = 2.0 * math.pi * doy / 365.25
    ang2 = 4.0 * math.pi * doy / 365.25
    seasonal_h = 0.4 * np.sin(ang1) - 0.3 * np.cos(ang2)
    h = seasonal_h + rng.normal(0.0, 0.7, size=n_f)

    true_vv_slope = -1.25
    true_vh_slope = -0.60
    vv = -10.0 + true_vv_slope * h + 3.5 * np.sin(ang1) - 2.0 * np.cos(ang1) + 1.5 * np.sin(ang2)
    vh = -16.0 + true_vh_slope * h - 2.5 * np.cos(ang1) + 1.8 * np.cos(ang2)

    res_ok = compute_deseasonalized_radar_tide_slope(mjd, h, vv, vh)
    assert res_ok["status"] == "ok"
    assert res_ok["n_frames"] == n_f
    assert math.isclose(res_ok["vv_slope_db_per_m"], true_vv_slope, abs_tol=1e-6)
    assert math.isclose(res_ok["vh_slope_db_per_m"], true_vh_slope, abs_tol=1e-6)
    assert res_ok["vv_p_value"] < 1e-6
    assert res_ok["vh_p_value"] < 1e-6

def test_canopy_boundary_diag_reload_indep_vh_and_loso_guard(tmp_path: Path) -> None:
    fx = _build_ms_two_site_fixture(tmp_path)
    proc_root, runs_root = fx["proc_root"], fx["runs_root"]

    z_a = zarr.open_group(str(proc_root / "site_a" / "site_a.zarr"), mode="r+")
    mjd_orig = np.asarray(z_a["s1"]["mjd"][:], dtype=np.float64)
    n_s1 = int(mjd_orig.shape[0])
    half = n_s1 // 2
    mjd_new = np.concatenate([
        np.linspace(MJD_2023_START - 200.0, MJD_2023_START - 20.0, half),
        np.linspace(MJD_2023_START + 20.0, MJD_2023_START + 220.0, n_s1 - half),
    ])
    z_a["s1"]["mjd"][:] = mjd_new
    raw_s1 = np.asarray(z_a["s1"]["raw_int16"][:], dtype=np.int16)
    raw_s1[:half, 1, :, 60:80] = int(round(-16.0 * 100))
    raw_s1[:half, 1, :, 80:100] = int(round(-13.5 * 100))
    raw_s1[half:, 1, :, 60:100] = int(round(-22.0 * 100))
    z_a["s1"]["raw_int16"][:] = raw_s1

    cfg_sar = _make_ms_train_cfg(
        proc_root, runs_root, model_name="sar_tdt_unet_full", protocol="single_site", sites=["site_a"]
    )
    m_sar = run_experiment(cfg_sar, exp_name="diag_sar_unet", allow_cpu=True)

    cfg_ms = _make_ms_train_cfg(
        proc_root, runs_root, model_name="tdt_ms_unified", protocol="single_site", sites=["site_a"]
    )
    m_ms = run_experiment(cfg_ms, exp_name="diag_ms_unified", allow_cpu=True)

    cfg_ms_nt = _make_ms_train_cfg(
        proc_root, runs_root, model_name="tdt_ms_s1_s2_no_tide", protocol="single_site", sites=["site_a"]
    )
    m_ms_nt = run_experiment(cfg_ms_nt, exp_name="diag_ms_notide", allow_cpu=True)

    rdir_ms = Path(m_ms["run_dir"])
    info_ms = load_run_for_diagnostics(rdir_ms, torch.device("cpu"))
    assert info_ms["supports_s2_ref"] is True
    assert info_ms["model"].use_s2 is True
    assert info_ms["model"].film_scope == "decoder_inund_only"
    assert "s2_refl_mean" in info_ms["stats"]

    import shutil as _shutil

    tampered_dir = tmp_path / "tampered_ms_run"
    _shutil.copytree(rdir_ms, tampered_dir)
    t_ckpt = torch.load(tampered_dir / "best.pt", map_location="cpu", weights_only=False)
    t_ckpt["model_cfg"]["use_s2"] = False
    torch.save(t_ckpt, tampered_dir / "best.pt")
    with pytest.raises(RuntimeError, match="use_s2 mismatch"):
        load_run_for_diagnostics(tampered_dir, torch.device("cpu"))

    sar_only_dir = tmp_path / "true_sar_only_run"
    _shutil.copytree(Path(m_sar["run_dir"]), sar_only_dir)
    leg_ckpt = torch.load(sar_only_dir / "best.pt", map_location="cpu", weights_only=False)
    for k in list(leg_ckpt["stats"].keys()):
        if str(k).startswith("s2_refl_"):
            leg_ckpt["stats"].pop(k, None)
    torch.save(leg_ckpt, sar_only_dir / "best.pt")
    info_leg = load_run_for_diagnostics(sar_only_dir, torch.device("cpu"))
    assert info_leg["supports_s2_ref"] is False
    assert not any(str(k).startswith("s2_refl_") for k in info_leg["stats"])

    cfg_sar_nt = _make_ms_train_cfg(
        proc_root, runs_root, model_name="tdt_ms_sar_only_no_tide", protocol="single_site", sites=["site_a"]
    )
    cfg_sar_nt["loss"]["lambda_mono_real"] = 0.0
    cfg_sar_nt["loss"]["lambda_mono"] = 0.0
    cfg_sar_nt["loss"]["lambda_mono_cf"] = 0.0
    m_sar_nt = run_experiment(cfg_sar_nt, exp_name="diag_ms_sar_notide", allow_cpu=True)

    out_sp = tmp_path / "diag_spatial"
    rep_sp = run_canopy_boundary_diagnostics(
        [sar_only_dir, m_ms["run_dir"], m_ms_nt["run_dir"], m_sar_nt["run_dir"]],
        split="test_spatial",
        out_dir=out_sp,
        eval_batch_size=2,
        min_unique_px=100,
        max_sweep_patches_per_site=2,
        allow_cpu=True,
    )
    parsed = json.loads((out_sp / "canopy_boundary_report.json").read_text(encoding="utf-8"))
    assert len(parsed["models"]) == 4

    ms_nt_deltas = [
        d for d in parsed["paired_deltas"]
        if d["model_name"] == "tdt_ms_unified" and d["ref_kind"] == "ref_no_tide"
    ]
    sar_nt_deltas = [
        d for d in parsed["paired_deltas"]
        if d["model_name"] == "sar_tdt_unet_full" and d["ref_kind"] == "ref_no_tide"
    ]
    assert ms_nt_deltas and all(d["ref_model_name"] == "tdt_ms_s1_s2_no_tide" for d in ms_nt_deltas)
    assert sar_nt_deltas and all(d["ref_model_name"] == "tdt_ms_sar_only_no_tide" for d in sar_nt_deltas)
    assert "delta_dyn_pr_auc" in ms_nt_deltas[0]
    assert "delta_within_px_tAUC" in ms_nt_deltas[0]
    assert any(d["axis"] == "radar_vh_indep_fixed" for d in ms_nt_deltas)
    assert any(d["axis"] == "radar_vh_indep_quartile" for d in ms_nt_deltas)

    cov_a = parsed["site_covariate_summary"]["site_a"]
    indep_meta = cov_a["radar_vh_time_independent"]
    assert indep_meta["scheme"] == "2022_to_2023"
    assert indep_meta["available"] is True
    assert indep_meta["n_ref_total_frames"] == half
    assert indep_meta["n_eval_frames"] == n_s1 - half

    ms_res = next(m for m in parsed["models"] if m["model_name"] == "tdt_ms_unified")
    indep_bins = ms_res["strata_per_site_time_independent"]["site_a"]["radar_vh_indep_fixed"]
    assert indep_bins["-16.5_-15.5"]["n_unique_px"] > 0
    assert indep_bins["ge_-14.5"]["n_unique_px"] > 0
    assert math.isclose(indep_bins["-16.5_-15.5"]["covariates"]["mean_vh_db"], -16.0, abs_tol=0.1)
    assert math.isclose(indep_bins["ge_-14.5"]["covariates"]["mean_vh_db"], -13.5, abs_tol=0.1)

    hz_c2 = ms_res["strata_per_site"]["site_a"]["hydrological_zone"]["C2"]
    assert "pr_auc" in hz_c2["dynamic"]
    assert "brier" in hz_c2["dynamic"]
    assert "within_px_tAUC" in hz_c2["dynamic"]
    assert hz_c2["radar_tide_slope"]["status"] == "ok"
    assert hz_c2["radar_tide_slope"]["n_frames"] >= 10

    rep_db = run_canopy_boundary_diagnostics(
        [m_ms["run_dir"]],
        split="test_double",
        eval_batch_size=2,
        min_unique_px=100,
        max_sweep_patches_per_site=2,
        allow_cpu=True,
    )
    assert rep_db["site_covariate_summary"]["site_a"]["radar_vh_time_independent"]["scheme"] == "train_t_to_test_t"

    cfg_loso = _make_ms_train_cfg(
        proc_root, runs_root, model_name="tdt_ms_unified",
        protocol="loso", sites=["site_a", "site_b"], target_site="site_b",
    )
    m_loso = run_experiment(cfg_loso, exp_name="diag_ms_loso", allow_cpu=True)
    out_loso = tmp_path / "diag_loso"
    rep_loso = run_canopy_boundary_diagnostics(
        [m_loso["run_dir"]],
        split="loso_test",
        out_dir=out_loso,
        eval_batch_size=2,
        min_unique_px=100,
        max_sweep_patches_per_site=2,
        allow_cpu=True,
    )
    assert rep_loso["optical_ndvi_omitted_loso_guard"] is True
    assert rep_loso["force_drop_s2"] is False
    assert rep_loso["models"][0]["force_drop_s2"] is False
    assert "optical_ndvi_fixed" not in rep_loso["models"][0]["strata_pooled"]
    assert "radar_vh_indep_fixed" in rep_loso["models"][0]["strata_pooled_time_independent"]
    assert rep_loso["models"][0]["time_independent_cohort_isolated"] is True

    out_loso_fb = tmp_path / "diag_loso_fallback"
    rep_loso_fb = run_canopy_boundary_diagnostics(
        [m_loso["run_dir"]],
        split="loso_test",
        out_dir=out_loso_fb,
        eval_batch_size=2,
        min_unique_px=100,
        max_sweep_patches_per_site=2,
        force_drop_s2=True,
        allow_cpu=True,
    )
    assert rep_loso_fb["force_drop_s2"] is True
    assert rep_loso_fb["models"][0]["force_drop_s2"] is True
    assert rep_loso_fb["models"][0]["effective_uses_s2_ref"] is False
    assert rep_loso_fb["optical_ndvi_omitted_loso_guard"] is True
    assert _provenance_matches(rep_loso["models"][0], rep_loso_fb["models"][0]) is False

def test_experiment_presets_completeness_and_anti_drift_guard(tmp_path: Path) -> None:
    expected_presets = {
        "sar_zero_param": ("sar_zero_param", False, 0.0, 0.0, 0.0),
        "s2_ref_only_unet": ("s2_ref_only_unet", True, 0.0, 0.0, 0.0),
        "tdt_ms_sar_only_no_tide": ("tdt_ms_sar_only_no_tide", False, 0.0, 0.0, 0.0),
        "tdt_ms_sar_only_no_tide_realmono": ("tdt_ms_sar_only_no_tide", False, 0.0, 0.10, 0.0),
        "tdt_ms_sar_only_mono": ("tdt_ms_sar_only_tide", False, 0.0, 0.10, 0.05),
        "tdt_ms_s1_s2_no_tide": ("tdt_ms_s1_s2_no_tide", True, 0.40, 0.0, 0.0),
        "tdt_ms_s1_s2_nomono": ("tdt_ms_unified", True, 0.40, 0.0, 0.0),
        "tdt_ms_unified_mono_nodrop": ("tdt_ms_unified", True, 0.0, 0.10, 0.05),
        "tdt_ms_unified_mono": ("tdt_ms_unified", True, 0.40, 0.10, 0.05),
        "unet_r18_ms_concat_mono": ("unet_r18_ms_concat", True, 0.40, 0.10, 0.05),
    }
    assert set(EXPERIMENT_PRESETS.keys()) == set(expected_presets.keys())
    assert len(EXPERIMENT_PRESETS) == 10

    base_cfg = load_train_config(Path("configs/train.yaml"))
    for pid, (mname, inc_s2, drop_p, l_real, l_cf) in expected_presets.items():
        cfg_p = apply_experiment_preset(base_cfg, pid)
        assert cfg_p["preset"] == pid
        assert cfg_p["model"]["name"] == mname
        assert cfg_p["data"]["include_s2_ref"] is inc_s2
        assert math.isclose(cfg_p["data"]["s2_drop_prob"], drop_p, abs_tol=1e-9)
        assert math.isclose(cfg_p["loss"]["lambda_mono_real"], l_real, abs_tol=1e-9)
        assert math.isclose(cfg_p["loss"]["lambda_mono"], l_real, abs_tol=1e-9)
        assert math.isclose(cfg_p["loss"]["lambda_mono_cf"], l_cf, abs_tol=1e-9)
        assert validate_experiment_preset(cfg_p) == pid

    cfg_drift = apply_experiment_preset(base_cfg, "tdt_ms_s1_s2_nomono")
    cfg_drift["loss"]["lambda_mono_real"] = 0.10
    with pytest.raises(ValueError, match="lambda_mono_real"):
        validate_experiment_preset(cfg_drift)

    with pytest.raises(ValueError, match="lambda_mono_real"):
        train_main(
            [
                "--config",
                "configs/train.yaml",
                "--preset",
                "tdt_ms_s1_s2_nomono",
                "--lambda_mono_real",
                "0.10",
            ]
        )

    with pytest.raises(ValueError, match="film_scope"):
        train_main(
            [
                "--preset",
                "tdt_ms_unified_mono",
                "--film_scope",
                "backbone_and_decoder",
            ]
        )
    cfg_no_fs = apply_experiment_preset(base_cfg, "tdt_ms_unified_mono")
    cfg_no_fs["model"].pop("film_scope", None)
    with pytest.raises(ValueError, match="film_scope"):
        validate_experiment_preset(cfg_no_fs)

    cfg_legacy_dir = apply_experiment_preset(base_cfg, "tdt_ms_unified_mono")
    cfg_legacy_dir["paths"]["processed_dir"] = "data/processed_sar"
    with pytest.raises(ValueError, match="legacy SAR-only store"):
        validate_experiment_preset(cfg_legacy_dir)

    from src.eval.evaluator import _WithinPixelAcc

    acc_prec = _WithinPixelAcc()
    mask_1x1 = np.ones((1, 1), dtype=bool)
    acc_prec.update(
        site="s", patch_yx=(0, 0), scene_id="dry", donor_scene_id="d0", h_val=-0.5,
        probs_2d=np.array([[0.50000]], dtype=np.float32), tgts_2d=np.array([[0.0]], dtype=np.float32),
        mask_2d=mask_1x1, grid_width=16,
    )
    acc_prec.update(
        site="s", patch_yx=(0, 0), scene_id="wet", donor_scene_id="d1", h_val=+0.5,
        probs_2d=np.array([[0.50001]], dtype=np.float32), tgts_2d=np.array([[1.0]], dtype=np.float32),
        mask_2d=mask_1x1, grid_width=16,
    )
    res_prec = acc_prec.finalize()
    assert res_prec["temporal_concordance"] == pytest.approx(1.0, abs=1e-9)
    assert res_prec["mean_dp_wet_minus_dry"] == pytest.approx(1e-5, abs=1e-7)

    parser = train_build_argparser()
    for pid in expected_presets:
        parsed_args = parser.parse_args(["--preset", pid])
        assert parsed_args.preset == pid
        assert parsed_args.config is None

    fx = _build_ms_two_site_fixture(tmp_path)
    cfg_run = apply_experiment_preset(
        _make_ms_train_cfg(
            fx["proc_root"], fx["runs_root"], model_name="tdt_ms_unified", protocol="single_site", sites=["site_a"]
        ),
        "tdt_ms_s1_s2_nomono",
    )
    m_res = run_experiment(cfg_run, allow_cpu=True)
    assert m_res["preset"] == "tdt_ms_s1_s2_nomono"
    assert m_res["n_params"] > 0
    assert m_res["approx_macs_or_encoder_count"]["n_params"] == m_res["n_params"]
    assert m_res["approx_macs_or_encoder_count"]["n_encoders"] == 2
