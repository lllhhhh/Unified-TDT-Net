"""FES2022b astronomical tide height and rate query interface via pyFES."""

import os
import warnings
from datetime import datetime, timezone
import numpy as np
from typing import List, Optional, Tuple, Union

try:
    import pyfes
    HAS_PYFES = True
except ImportError:
    HAS_PYFES = False

_MJD_EPOCH = np.datetime64('1858-11-17T00:00:00', 'ns')
_UNIX_EPOCH_MJD = 40587.0
_UTC_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

def ms_to_mjd(time_start_ms: Union[float, int, List[float], np.ndarray]) -> np.ndarray:
    ms_arr = np.asarray(time_start_ms, dtype=np.float64)
    return _UNIX_EPOCH_MJD + ms_arr / 86_400_000.0

def datetime64_to_mjd(dt: np.ndarray) -> np.ndarray:
    dt = np.asarray(dt, dtype='datetime64[ns]')
    if np.isnat(dt).any():
        raise ValueError("Cannot convert NaT datetime64 value to MJD.")
    delta_ns = (dt - _MJD_EPOCH).astype(np.float64)
    return delta_ns / (24.0 * 3600.0 * 1e9)

def mjd_to_datetime64(mjd: np.ndarray) -> np.ndarray:
    mjd = np.asarray(mjd, dtype=np.float64)
    delta_ns = mjd * (24.0 * 3600.0 * 1e9)
    return (_MJD_EPOCH + delta_ns.astype('timedelta64[ns]')).astype('datetime64[ns]')

def is_strict_utc_iso(value: str) -> bool:
    s = str(value).strip()
    if not s or s.lower() == "nat":
        return False
    if ("T" not in s and " " not in s) or ":" not in s:
        return False
    s_clean = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        datetime.fromisoformat(s_clean)
    except ValueError:
        return False
    return True

def iso_to_mjd(times: Union[List[str], np.ndarray]) -> np.ndarray:
    if isinstance(times, np.ndarray) and np.issubdtype(times.dtype, np.datetime64):
        return datetime64_to_mjd(times)

    seq = times.tolist() if isinstance(times, np.ndarray) else list(times)
    mjd_out = np.empty(len(seq), dtype=np.float64)
    for i, t in enumerate(seq):
        if isinstance(t, np.datetime64):
            mjd_out[i] = float(datetime64_to_mjd(np.array([t]))[0])
            continue
        s = str(t).strip()
        if not s or s.lower() == "nat":
            raise ValueError("Cannot convert NaT/empty ISO string to MJD.")
        s_norm = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
        try:
            parsed = datetime.fromisoformat(s_norm)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO timestamp: {t!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        else:
            parsed = parsed.astimezone(timezone.utc)
        mjd_out[i] = _UNIX_EPOCH_MJD + (parsed - _UTC_UNIX_EPOCH).total_seconds() / 86_400.0
    return mjd_out

class FES2022Query:

    def __init__(self, model_dir: str, model_name: str = 'FES2022',
                 definition_file: Optional[str] = None,
                 yaml_config: Optional[str] = None):
        if not HAS_PYFES:
            raise ImportError(
                "pyFES is required. Install via conda-forge: conda install -c conda-forge pyfes\n"
                "GitHub: https://github.com/CNES/aviso-fes"
            )

        self.model_dir = os.path.abspath(str(model_dir))
        self._norm_stats = None
        self.last_nan_count: int = 0
        self.last_flags: Optional[np.ndarray] = None

        if yaml_config:
            yaml_path = yaml_config
        else:
            yaml_path = os.path.join(self.model_dir, 'ocean_tide.yaml')

        if not os.path.exists(yaml_path):
            raise FileNotFoundError(
                f"pyFES YAML config not found: {yaml_path}\n"
                f"Please create the YAML config file, e.g., data/fes2022/ocean_tide.yaml"
            )

        print(f"[FES2022] pyFES model dir: {self.model_dir}")
        print(f"[FES2022] YAML config: {yaml_path}")

        cwd = os.getcwd()
        os.chdir(self.model_dir)
        try:
            self._config = pyfes.config.load(yaml_path)
        finally:
            os.chdir(cwd)

        self._model = self._config.models['tide']
        self._settings = self._config.settings

        print(f"[FES2022] pyFES model loaded")

    def query_vectorized(self, lons: np.ndarray, lats: np.ndarray,
                         mjd: np.ndarray, mode: str = "auto",
                         fill_nan: bool = True,
                         return_flags: bool = False,
                         dtype=np.float32) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        if mode not in ("auto", "timeseries", "drift"):
            raise ValueError(f"Unsupported FES query mode: {mode}")

        lons = np.asarray(lons, dtype=np.float64)
        lats = np.asarray(lats, dtype=np.float64)
        mjd = np.asarray(mjd, dtype=np.float64)

        dates_1d = mjd_to_datetime64(mjd)

        use_timeseries = (
            mode == "timeseries"
            or (mode == "auto" and lons.ndim == 1 and dates_1d.ndim == 1
                and lons.shape[0] != dates_1d.shape[0])
        )
        if use_timeseries:
            if lons.ndim != 1 or lats.ndim != 1 or dates_1d.ndim != 1:
                raise ValueError("timeseries mode requires 1D lons, lats, and mjd")
            if lons.shape[0] != lats.shape[0]:
                raise ValueError(f"lons/lats length mismatch: {lons.shape[0]} != {lats.shape[0]}")
            N, T = lons.shape[0], dates_1d.shape[0]
            dates_b = np.broadcast_to(dates_1d[np.newaxis, :], (N, T)).ravel()
            lons_b = np.broadcast_to(lons[:, np.newaxis], (N, T)).ravel()
            lats_b = np.broadcast_to(lats[:, np.newaxis], (N, T)).ravel()
            original_shape = (N, T)
        else:
            lons, lats, dates_1d = np.broadcast_arrays(lons, lats, dates_1d)
            original_shape = lons.shape
            lons_b, lats_b, dates_b = lons.ravel(), lats.ravel(), dates_1d.ravel()

        tide_cm, lp_cm, flags = pyfes.evaluate_tide(
            self._model, dates_b, lons_b, lats_b,
            settings=self._settings,
        )

        total_tide_m = (np.asarray(tide_cm, dtype=np.float64) +
                        np.asarray(lp_cm, dtype=np.float64)) / 100.0
        flags_arr = np.asarray(flags).reshape(original_shape)

        nan_count = int(np.isnan(total_tide_m).sum())
        self.last_nan_count = nan_count
        self.last_flags = flags_arr
        if nan_count > 0:
            total = max(int(total_tide_m.size), 1)
            action = "replacing with 0.0m" if fill_nan else "preserving NaN (fill_nan=False)"
            print(f"[FES2022][Warning] {nan_count}/{total} ({nan_count / total:.1%}) "
                  f"queries returned NaN (likely land-masked); {action}")
        if fill_nan:
            total_tide_m = np.nan_to_num(total_tide_m, nan=0.0)

        out_tide = np.array(total_tide_m, dtype=dtype).reshape(original_shape)
        if return_flags:
            return out_tide, flags_arr
        return out_tide

    def query_single(self, lon: float, lat: float,
                     time: str) -> float:
        mjd = iso_to_mjd([time])
        result = self.query_vectorized(
            np.array([lon]), np.array([lat]), mjd
        )
        return float(result.ravel()[0])

    def query_batch(self, lons, lats, times, fill_nan: bool = True,
                    return_flags: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        lons = np.asarray(lons, dtype=np.float64)
        lats = np.asarray(lats, dtype=np.float64)

        if isinstance(times, (list, tuple)):
            mjd = iso_to_mjd(times)
        elif np.issubdtype(np.asarray(times).dtype, np.datetime64):
            mjd = datetime64_to_mjd(times)
        else:
            mjd = np.asarray(times, dtype=np.float64)

        result = self.query_vectorized(
            lons, lats, mjd, mode="drift", fill_nan=fill_nan, return_flags=return_flags
        )
        if return_flags:
            tide, flags = result
            return (tide.ravel() if tide.ndim > 1 else tide,
                    flags.ravel() if flags.ndim > 1 else flags)
        return result.ravel() if result.ndim > 1 else result

    def query_scenes_tide(self, scene_list: List[dict],
                          center_lon: float, center_lat: float,
                          allow_noon_fallback: bool = False,
                          fill_nan: bool = False) -> np.ndarray:
        if not scene_list:
            return np.zeros((0,), dtype=np.float32)

        mjd_list: List[float] = []
        used_legacy_noon = False
        for idx, s in enumerate(scene_list):
            ms_raw = s.get("time_start_ms")
            ms_val: Optional[float] = None
            if ms_raw not in (None, ""):
                try:
                    cand = float(ms_raw)
                    if np.isfinite(cand):
                        ms_val = cand
                except (TypeError, ValueError):
                    pass

            iso_raw = s.get("utc_iso")
            iso_str = str(iso_raw).strip() if iso_raw not in (None, "") else ""

            if ms_val is not None:
                mjd_list.append(float(ms_to_mjd(ms_val)))
            elif iso_str and is_strict_utc_iso(iso_str):
                mjd_list.append(float(iso_to_mjd([iso_str])[0]))
            elif allow_noon_fallback and s.get("date_str"):
                used_legacy_noon = True
                mjd_list.append(float(iso_to_mjd([str(s["date_str"]).strip() + "T12:00:00"])[0]))
            else:
                raise ValueError(
                    f"Scene index {idx} lacks exact finite UTC timestamp (`time_start_ms` or full `utc_iso`). "
                    "Hardcoded 12:00 UTC fallback is disabled to prevent tidal phase corruption; "
                    "pass exact timestamps or set allow_noon_fallback=True explicitly."
                )

        if used_legacy_noon:
            warnings.warn(
                "query_scenes_tide() fell back to hardcoded 12:00 UTC from date_str; "
                "provide exact `time_start_ms` or full `utc_iso` for tidal physics.",
                UserWarning,
                stacklevel=2,
            )

        mjd = np.asarray(mjd_list, dtype=np.float64)
        return self.query_vectorized(
            np.array([center_lon], dtype=np.float64),
            np.array([center_lat], dtype=np.float64),
            mjd,
            mode="timeseries",
            fill_nan=fill_nan,
        ).ravel()

    def query_patches_tide(self, patch_lons: np.ndarray,
                           patch_lats: np.ndarray,
                           mjd_1d: np.ndarray,
                           chunk_size: int = 10000,
                           fill_nan: bool = True) -> np.ndarray:
        N = len(patch_lons)
        T = len(mjd_1d)
        patch_lons = np.asarray(patch_lons, dtype=np.float64)
        patch_lats = np.asarray(patch_lats, dtype=np.float64)
        mjd_1d = np.asarray(mjd_1d, dtype=np.float64)

        tide_matrix = np.zeros((N, T), dtype=np.float32)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            tide_matrix[start:end] = self.query_vectorized(
                patch_lons[start:end], patch_lats[start:end], mjd_1d,
                mode="timeseries", fill_nan=fill_nan,
            )

        return tide_matrix

    def compute_norm_stats(self, lons, lats, times) -> Tuple[float, float]:
        tide_levels = self.query_batch(
            np.asarray(lons), np.asarray(lats), times
        )
        mean = float(tide_levels.mean())
        std = float(tide_levels.std())
        self._norm_stats = (mean, std)
        return mean, std

    def normalize(self, tide_levels: np.ndarray,
                  method: str = 'zscore', reset_stats: bool = False) -> np.ndarray:
        if reset_stats:
            self._norm_stats = None
        tide_levels = np.asarray(tide_levels, dtype=np.float32)

        if method == 'zscore':
            if self._norm_stats is None:
                mean = float(np.nanmean(tide_levels))
                std = float(np.nanstd(tide_levels))
            else:
                mean, std = self._norm_stats
            normalized = (tide_levels - mean) / (std + 1e-8)
            return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

        elif method == 'minmax':
            t_min = float(np.nanmin(tide_levels))
            t_max = float(np.nanmax(tide_levels))
            normalized = (tide_levels - t_min) / (t_max - t_min + 1e-8)
            return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

        else:
            raise ValueError(f"Unknown normalization method: {method}")

    def close(self):
        pass

if __name__ == "__main__":
    fes = FES2022Query("./data/fes2022")
    tide = fes.query_single(89.0, 22.0, "2020-03-15T10:00:00")
    print(f"Tide height: {tide:.3f}m")
