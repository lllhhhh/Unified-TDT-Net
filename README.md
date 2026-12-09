# Unified TDT-Net

Reference implementation for the manuscript:

> **Tide-Monotonic Multi-Source Retrieval of Mangrove–Intertidal Inundation Dynamics and C-Band SAR Canopy Observability Boundaries**

## Overview

Unified TDT-Net is a non-circular, physics-guided multi-source deep learning framework for mapping coastal hydrological zonation, long-term intertidal hydroperiod, and instantaneous tidal inundation across cloudy mangrove–intertidal ecotones.

Key components implemented in this repository:

- **Non-Circular Optical Reference Isolation (`src/data/`)**: Pre-reserves one clear low-tide Sentinel-2 reference scene ($\mathrm{S2}_{\mathrm{ref}}$) prior to lag estimation, static labeling, normalization, and dynamic donor matching, with 5-strip spatial blocking ($\ge 160\text{ m}$ buffers) and 14-day spring–neap temporal blocking.
- **Dual-Stream Gated Fusion & Decoder-Level Tidal FiLM (`src/models/`)**: Combines multi-temporal Sentinel-1 SAR and archived $\mathrm{S2}_{\mathrm{ref}}$ features via masked five-scale gated fusion trained with 40% modality dropout for identity-guarded SAR-only fallback, while isolating seven-dimensional relative tidal conditioning to the final inundation decoder head under real-pair and counterfactual monotonicity penalties.
- **Honest Multi-Task Evaluation & Canopy Observability Diagnostics (`src/eval/`)**: Implements within-pixel temporal concordance ($\mathrm{tAUC}$), monotonicity violation rate ($\mathrm{MVR}$), test-time causal tidal interventions, fixed-pair leave-one-site-out (LOSO) phase-lag sensitivity, and label-free deseasonalized radar–tide slope ($\partial\mathrm{VV}/\partial h$) diagnostics.

## 1. Repository Structure

```text
.
├── configs/
│   ├── dataset.yaml                            # Dataset build, split isolation, and tidal lag config
│   ├── train.yaml                              # Model architecture, monotonicity loss, and training config
│   └── ocean_tide.example.yaml                 # Example pyFES YAML config for FES2022b 8-constituent NetCDFs
├── scripts/
│   ├── gee_export_multisource.js               # Google Earth Engine export script (S1/S2/auxiliary layers)
│   └── gee_export_extreme_tide_supplement.js   # Targeted extreme-tide Sentinel-2 GEE export script
├── src/
│   ├── device.py                               # Device selection (CUDA / Intel XPU / CPU) and BF16 context
│   ├── train.py                                # Main training and evaluation CLI (10 presets, LOSO, interventions)
│   ├── data/
│   │   ├── fes_query.py                        # FES2022b tidal harmonic queries via pyFES
│   │   ├── inspect_gee_exports.py              # Ingestion QC checks for exported GeoTIFF stacks
│   │   ├── labels.py                           # Connectivity, 5-strip spatial split, 14-day blocks, labels
│   │   ├── build_dataset.py                    # Streaming Zarr dataset builder with S2_ref isolation
│   │   └── dataset.py                          # PyTorch Dataset (modality dropout, cloud cutout, IPW)
│   ├── models/
│   │   ├── fpn.py                              # Feature Pyramid Network decoder block (used by FPN ablations)
│   │   ├── tdt_backbone.py                     # Shared ResNet-18 encoder and ResidualTidalFiLM module
│   │   ├── tdt_net.py                          # Unified TDT-Net (dual-stream gated fusion + decoder FiLM)
│   │   ├── baselines.py                        # Physical rules, linear/logistic, U-Net, DeepLabV3+, SegFormer
│   │   └── multitask_losses.py                 # Multi-task FP32 loss + real-pair & counterfactual monotonicity
│   └── eval/
│       ├── evaluator.py                        # Static/dynamic metrics, within-pixel tAUC, MVR, interventions
│       └── canopy_boundary_diag.py             # Stratified C-band canopy attenuation & observability analysis
├── tests/
│   ├── conftest.py
│   ├── test_dataset.py                         # Synthetic fixtures and dataset isolation unit tests
│   └── test_multisource_pipeline.py            # Multi-source fusion, monotonicity, and evaluation tests
├── LICENSE
├── .gitignore
└── requirements.txt
```

## 2. Environment Setup

Python 3.10+ with PyTorch (CUDA or Intel XPU recommended) is required:

1. Install PyTorch and torchvision matching your GPU backend (CUDA or Intel XPU) from the official PyTorch index.
2. Install the Python dependencies (note that Zarr v2, `zarr>=2.18,<3`, is required):

```bash
pip install -r requirements.txt
```

3. *(Optional — required only for FES2022b tide queries in §4.1–4.2; not required for the offline verification tests in §3)* Install `pyfes` via `conda-forge`:

```bash
conda install -c conda-forge pyfes
```

## 3. Standalone Verification (No External Data Required)

All core data-isolation invariants, dual-stream gated fusion, bit-exact SAR-only fallback, decoder-level tidal FiLM invariance, monotonicity penalties, causal tidal interventions, and canopy observability diagnostics can be verified offline using synthetic fixtures:

```bash
pytest tests/test_multisource_pipeline.py -v
```

## 4. End-to-End Reproduction Workflow

### 4.1 Data Acquisition

1. Run `scripts/gee_export_multisource.js` and `scripts/gee_export_extreme_tide_supplement.js` in Google Earth Engine to export Sentinel-1 GRD (`VV, VH`, without terrain sea-masking), Sentinel-2 L2A (`B02, B03, B04, B08, B11, B12, SCL`), ESA WorldCover 2021 v200, Murray Global Intertidal Change, JRC Global Surface Water, and Copernicus GLO-30 DEM into `data/gee_raw/<site>/` for `gaoqiao_shankou`, `maipo_futian`, and `sundarbans_west`.
2. Download the FES2022b ocean tide atlas (`https://doi.org/10.24400/527896/A01-2024.004`) to `data/fes2022/` and copy `configs/ocean_tide.example.yaml` to `data/fes2022/ocean_tide.yaml` (adjusting relative NetCDF paths if needed).
3. *(External harmonic validation)* Independent UHSLC research-quality hourly tide-gauge records (`https://doi.org/10.7289/V5V40S7W`, Stations 329 and 124) were used externally to validate FES2022b harmonic accuracy (Section 2.3 of the manuscript) and are not required to run the training or evaluation pipeline.

### 4.2 Ingestion QC & Non-Circular Zarr Dataset Build

Run full-resolution ingestion quality checks (verifying SAR swath validity, VV > VH polarization order, optical clarity, and offshore FES2022b finiteness):

```bash
python -m src.data.inspect_gee_exports --raw_dir data/gee_raw --fes_dir data/fes2022 --stride 1
```

Build the streaming multi-source Zarr stores in `data/processed_multisource/`:

```bash
python -m src.data.build_dataset --config configs/dataset.yaml
```

### 4.3 Training & Evaluation

Pooled multi-source Unified TDT-Net (repeat across seeds `42`, `1024`, `2026`):

```bash
python -m src.train --config configs/train.yaml --preset tdt_ms_unified_mono --protocol pooled --seed 42 --cache_in_memory --exp_name pooled_tdt_ms_unified_mono
```

Three-fold leave-one-site-out (LOSO) cross-estuary transfer (`gaoqiao_shankou`, `maipo_futian`, `sundarbans_west`):

```bash
python -m src.train --config configs/train.yaml --preset tdt_ms_unified_mono --protocol loso --target_site gaoqiao_shankou --seed 42 --cache_in_memory --exp_name loso_gaoqiao_shankou_tdt_ms_unified_mono
```

Available `--preset` identifiers matching manuscript Tables 2–5 and Table S2:

- `sar_zero_param`
- `s2_ref_only_unet`
- `tdt_ms_sar_only_no_tide`
- `tdt_ms_sar_only_no_tide_realmono`
- `tdt_ms_sar_only_mono`
- `tdt_ms_s1_s2_no_tide`
- `tdt_ms_s1_s2_nomono`
- `tdt_ms_unified_mono_nodrop`
- `tdt_ms_unified_mono`
- `unet_r18_ms_concat_mono`

Additional standalone baselines (e.g., `unet_r18_concat`, `deeplabv3plus_r18_concat`, `segformer_b0_concat`) can be launched directly via `--model <MODEL_NAME>`. Pass `--allow_cpu` if running without a CUDA or Intel XPU device.

### 4.4 Stratified C-Band Canopy Observability Diagnostics

Run full multi-source and SAR-only fallback (`--force_drop_s2`) canopy boundary diagnostics on any trained run directory (`--split` supports `test_spatial`, `test_double`, and `loso_test`):

```bash
python -m src.eval.canopy_boundary_diag --run_dirs <RUN_DIR> --split test_spatial --out_dir <DIAG_DIR>
python -m src.eval.canopy_boundary_diag --run_dirs <RUN_DIR> --split test_spatial --force_drop_s2 --out_dir <DIAG_FB_DIR>
```

## 5. License

This project is released under the [MIT License](LICENSE).
