"""Hydrological and compute metrics."""
import statistics
import time
import tracemalloc
from typing import Callable

import numpy as np
from scipy.signal import find_peaks


# ---------------------------------------------------------------------------
# Hydrological skill scores
# ---------------------------------------------------------------------------

def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """Nash-Sutcliffe efficiency, one basin: 1 - sum((obs-sim)^2) / sum((obs-mean(obs))^2).
    NaN when obs is constant. Aggregation across basins (median, IQR) is done by the caller."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom < 1e-8:
        return np.nan
    return float(1 - np.sum((obs - sim) ** 2) / denom)


def kge(obs: np.ndarray, sim: np.ndarray) -> float:
    """Kling-Gupta efficiency, Gupta et al. (2009) form:
    1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2), r = Pearson correlation,
    alpha = std(sim)/std(obs), beta = mean(sim)/mean(obs). This is the primary KGE in v1 and v2.
    For the Kling et al. (2012) variant with the CV ratio see kge_2012."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    if np.std(obs) < 1e-8 or np.std(sim) < 1e-8:
        return np.nan
    r     = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(np.std(sim) / np.std(obs))
    beta  = float(np.mean(sim) / np.mean(obs)) if np.mean(obs) != 0 else np.nan
    if np.isnan(beta):
        return np.nan
    return float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def mpte(obs: np.ndarray, sim: np.ndarray, window: int = 5) -> float:
    """v1 Mean Peak Timing Error (days). Kept unchanged for v1 reproducibility.
    Peaks: find_peaks with prominence 0.5*std(obs) on both series, min distance `window`;
    each observed peak is matched to the nearest simulated peak with NO maximum distance;
    mean of |offset| in days. Superseded in v2 by peak_timing_error (AUDIT A9)."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    if len(obs) < 2 * window + 1:
        return np.nan

    prom = max(float(np.std(obs)) * 0.5, 1e-6)
    obs_peaks, _ = find_peaks(obs, prominence=prom, distance=window)
    sim_peaks, _ = find_peaks(sim, prominence=prom, distance=window)

    if len(obs_peaks) == 0 or len(sim_peaks) == 0:
        return np.nan

    errors = []
    for op in obs_peaks:
        diffs = np.abs(sim_peaks - op)
        nearest = int(diffs.min())
        errors.append(nearest)

    return float(np.mean(errors))


def pbias_hf(obs: np.ndarray, sim: np.ndarray, quantile: float = 0.98) -> float:
    """High-flow percent bias, one basin.
    High-flow days H = {t : obs_t >= q-quantile of obs over the arrays passed in}
    (v2 passes the basin's common evaluation set, so H is identical for every model).
    PBIAS-HF = 100 * sum_H(sim - obs) / sum_H(obs). Negative = underestimation."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    threshold = np.quantile(obs, quantile)
    idx = obs >= threshold
    if idx.sum() == 0:
        return np.nan
    obs_hf = obs[idx]
    sim_hf = sim[idx]
    denom = np.sum(obs_hf)
    if denom < 1e-8:
        return np.nan
    return float(100 * np.sum(sim_hf - obs_hf) / denom)


def kge_2012(obs: np.ndarray, sim: np.ndarray) -> float:
    """KGE' (Kling et al., 2012): variability term gamma = CV(sim)/CV(obs). Supplementary in v2."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    mo, ms = np.mean(obs), np.mean(sim)
    if np.std(obs) < 1e-8 or np.std(sim) < 1e-8 or mo == 0 or ms == 0:
        return np.nan
    r = float(np.corrcoef(obs, sim)[0, 1])
    beta = ms / mo
    gamma = (np.std(sim) / ms) / (np.std(obs) / mo)
    return float(1 - np.sqrt((r - 1) ** 2 + (gamma - 1) ** 2 + (beta - 1) ** 2))


def peak_timing_error(obs: np.ndarray, sim: np.ndarray, valid: np.ndarray,
                      window: int = 3, distance: int = 100) -> tuple:
    """v2 peak-timing error (MPTE), days; follows the peak-timing metric of the
    NeuralHydrology library (Kratzert et al., 2022).

    Arrays are full, calendar-contiguous daily series of one basin; `valid` marks the
    common evaluation set.
      1. Observed peaks: scipy find_peaks on obs (NaN/invalid days replaced by the minimum so
         they can never be peaks), min distance `distance` days, prominence = std(obs[valid]).
         Only peaks on valid days whose +-window neighbourhood is valid are kept.
      2. For each kept peak p: if sim[p] is a local maximum, error 0; otherwise error =
         |argmax(sim[p-window .. p+window]) - window|, so each error is in [0, window].
      3. Returns (mean error in days, number of peaks); (nan, 0) when no peak qualifies.
    Aggregation across basins: median, with the count of basins that had >=1 peak.
    """
    obs = np.asarray(obs, float)
    sim = np.asarray(sim, float)
    valid = np.asarray(valid, bool) & np.isfinite(obs) & np.isfinite(sim)
    if valid.sum() < 2 * window + 2:
        return np.nan, 0
    det = np.where(valid, obs, np.nanmin(obs[valid]))
    peaks, _ = find_peaks(det, distance=distance, prominence=float(np.std(obs[valid])))
    errs = []
    for p in peaks:
        lo, hi = p - window, p + window + 1
        if lo < 1 or hi > len(obs) - 1 or not valid[lo:hi].all():
            continue
        if sim[p] > sim[p - 1] and sim[p] > sim[p + 1]:
            errs.append(0.0)
        else:
            errs.append(float(abs(int(np.argmax(sim[lo:hi])) - window)))
    if not errs:
        return np.nan, 0
    return float(np.mean(errs)), len(errs)


def score_basin(obs: np.ndarray, sim: np.ndarray, valid: np.ndarray,
                hf_quantile: float = 0.98, peak_window: int = 3, peak_distance: int = 100) -> dict:
    """All v2 skill metrics for one basin on its common evaluation set (`valid`)."""
    o, s = np.asarray(obs, float)[valid], np.asarray(sim, float)[valid]
    out = {"n_eval": int(valid.sum())}
    if len(o) < 2:
        return {**out, "NSE": np.nan, "KGE": np.nan, "KGE_2012": np.nan, "r": np.nan,
                "alpha": np.nan, "beta": np.nan, "PBIAS_HF": np.nan, "MPTE": np.nan, "n_peaks": 0}
    out["NSE"] = nse(o, s)
    out["KGE"] = kge(o, s)
    out["KGE_2012"] = kge_2012(o, s)
    so = np.std(o)
    out["r"] = float(np.corrcoef(o, s)[0, 1]) if so > 1e-8 and np.std(s) > 1e-8 else np.nan
    out["alpha"] = float(np.std(s) / so) if so > 1e-8 else np.nan
    out["beta"] = float(np.mean(s) / np.mean(o)) if np.mean(o) != 0 else np.nan
    out["PBIAS_HF"] = pbias_hf(o, s, hf_quantile)
    out["MPTE"], out["n_peaks"] = peak_timing_error(obs, sim, valid, peak_window, peak_distance)
    return out


# ---------------------------------------------------------------------------
# Compute efficiency
# ---------------------------------------------------------------------------

def measure_latency(predict_fn: Callable, X, n_repeats: int = 100) -> tuple:
    """Returns (median_ms, std_ms)."""
    latencies = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        latencies.append((time.perf_counter() - t0) * 1000)
    return statistics.median(latencies), statistics.stdev(latencies)


def model_memory_mb(model) -> float:
    """PyTorch model parameter memory in MB."""
    try:
        import torch
        return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    except Exception:
        return _pickle_size_mb(model)


def _pickle_size_mb(obj) -> float:
    import pickle, io
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    return buf.tell() / 1e6


def sklearn_memory_mb(model) -> float:
    return _pickle_size_mb(model)
