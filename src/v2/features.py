"""Feature construction, target masks and baselines for the v2 pipeline.

Input convention (identical for every model family):
  * forcing (7 ERA5-Land variables, normalised): days <= t
  * static attributes (9, normalised)
  * past streamflow (only in *_ar variants): days <= t-1, via q_in / q_in_missing
Target: observed streamflow on day t (q_norm for training, q_obs in mm/day for scoring).

Target-day masks (functions of the data only, never of the model):
  * window_ok[t]:  all forcing values on days t-SEQ_LEN+1 .. t are present
  * train_mask:    window_ok & q_obs present                 (all families, all variants)
  * eval_mask:     window_ok & q_obs present & q_in present  (common evaluation set: every model
                   and both baselines can predict on exactly these days)
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.v2.config_v2 import DATA_V2, META_V2, PERIODS, SEQ_LEN, forcing_cols, v2_settings


# --------------------------------------------------------------------- loading
def load_frame(basin: str, data_dir: str = DATA_V2) -> pd.DataFrame:
    return pd.read_parquet(Path(data_dir) / f"{basin}.parquet")


def load_basin_list(meta_dir: str = META_V2) -> List[str]:
    return [l.strip() for l in Path(meta_dir, "basin_list.txt").read_text().splitlines() if l.strip()]


def load_static(meta_dir: str = META_V2) -> pd.DataFrame:
    return pd.read_parquet(Path(meta_dir) / "static_normalized.parquet")


def load_stats(meta_dir: str = META_V2) -> pd.DataFrame:
    return pd.read_parquet(Path(meta_dir) / "basin_stats.parquet")


def static_vector(static_df: pd.DataFrame, basin: str, n: int) -> np.ndarray:
    if basin in static_df.index:
        return static_df.loc[basin].values.astype(np.float32)
    return np.zeros(n, dtype=np.float32)


# ----------------------------------------------------------------------- masks
def window_ok(df: pd.DataFrame, seq_len: int = SEQ_LEN) -> np.ndarray:
    complete = df[forcing_cols()].notna().all(axis=1).astype(np.int32)
    return (complete.rolling(seq_len, min_periods=seq_len).sum() == seq_len).values


def period_mask(df: pd.DataFrame, period: str) -> np.ndarray:
    a, b = PERIODS[period]
    return ((df.index >= pd.Timestamp(a)) & (df.index <= pd.Timestamp(b)))


def train_mask(df: pd.DataFrame, period: str) -> np.ndarray:
    return window_ok(df) & df["q_obs"].notna().values & period_mask(df, period)


def eval_mask(df: pd.DataFrame, period: str = "test") -> np.ndarray:
    return train_mask(df, period) & df["q_in"].notna().values


# ---------------------------------------------------------------- tree inputs
def tabular_features(df: pd.DataFrame, static_vec: Optional[np.ndarray], ar: bool,
                     static_names: Optional[List[str]] = None) -> pd.DataFrame:
    """One row per calendar day; every lag is a calendar-day lag (continuous index)."""
    s = v2_settings()["inputs"]
    fc = forcing_cols()
    cols: Dict[str, pd.Series] = {}
    for c in fc:
        cols[c] = df[c]                                   # same-day forcing (day t)
    for lag in s["tree_lags"]:
        for c in fc:
            cols[f"{c}_lag{lag}"] = df[c].shift(lag)
    for w in s["tree_roll_windows"]:
        for c in fc:
            r = df[c].rolling(w, min_periods=w)           # days t-w+1 .. t
            cols[f"{c}_roll{w}_mean"] = r.mean()
            cols[f"{c}_roll{w}_std"] = r.std()
    if ar:
        q_in = df["q_in_norm"].where(df["q_in"].notna())  # NaN beyond the 3-day carry (trees handle NaN)
        for lag in s["tree_lags"]:
            cols[f"q_lag{lag}"] = q_in.shift(lag - 1)     # q_in[t] holds Q_{t-1} -> lag k = Q_{t-k}
        cols["q_in_missing"] = df["q_in_missing"]
    X = pd.DataFrame(cols, index=df.index).astype(np.float32)
    if static_vec is not None:
        names = static_names or [f"static_{i}" for i in range(len(static_vec))]
        for n, v in zip(names, static_vec):
            X[f"static_{n}"] = np.float32(v)
    return X


# ------------------------------------------------------------------ DL inputs
def dl_dynamic(df: pd.DataFrame, ar: bool) -> np.ndarray:
    """(T, F) float32. Forcing NaN stays NaN (such windows are masked out)."""
    cols = forcing_cols() + (["q_in_norm", "q_in_missing"] if ar else [])
    x = df[cols].to_numpy(np.float32, copy=True)
    if ar:
        x[:, -2] = np.nan_to_num(x[:, -2], nan=0.0)      # missing past flow -> 0 + mask = 1
    return x


# ------------------------------------------------------------------ baselines
def persistence(df: pd.DataFrame) -> np.ndarray:
    """Q_hat_t = last observed Q at or before t-1 (q_in, <= 3 days carried forward), mm/day."""
    return df["q_in"].to_numpy(np.float64)


def climatology(df: pd.DataFrame) -> np.ndarray:
    """Q_hat_t = mean observed Q of the training period on the same day of year (mm/day).
    Day 366 uses day 365's value."""
    tr = df.loc[period_mask(df, "train"), "q_obs"]
    doy_mean = tr.groupby(np.minimum(tr.index.day_of_year, 365)).mean()
    doy = np.minimum(df.index.day_of_year, 365)
    out = pd.Series(doy, index=df.index).map(doy_mean)
    return out.to_numpy(np.float64)


def denorm(pred_norm: np.ndarray, stats_row: pd.Series) -> np.ndarray:
    return pred_norm * stats_row["q_std"] + stats_row["q_mean"]


# ------------------------------------------------------------- basin subsets
def training_basins(all_basins: List[str], n: int, seed: int = 42) -> List[str]:
    """Shared basin list for budget n: identical for every model (fixes A3)."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(all_basins), size=n, replace=False)
    return sorted(all_basins[i] for i in pick)
