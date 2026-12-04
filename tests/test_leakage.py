"""Leakage tests for the feature pipeline.

Convention (state it in the paper):
  * target: streamflow on day t;
  * past streamflow may enter features only from days <= t-1;
  * weather forcing may enter from days <= t (same-day forcing is allowed,
    as in an operational setting with a same-day forcing forecast/nowcast).

Tests marked xfail(strict=True) reproduce confirmed v1 defects (see AUDIT.md).
Strict means they turn into failures once Phase 2 fixes the defect, so the
marker must then be removed.
"""
import locale

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.preprocess import build_tabular_features, clean_basin, gap_fill
from src.utils.config import CONFIGS_DIR, DYNAMIC_FEATURES, TARGET_COL

Q_LAGS = lambda cols: [c for c in cols if c.startswith(f"{TARGET_COL}_lag")]


def _feature_cols(tab):
    return [c for c in tab.columns if c != TARGET_COL]


# ------------------------------------------------------ tabular, contiguous
def test_streamflow_lags_use_only_past_days(synthetic_basin):
    tab = build_tabular_features(synthetic_basin.copy())
    day_index = pd.Series(np.arange(len(synthetic_basin)), index=synthetic_basin.index)
    t = day_index.loc[tab.index].values
    for col in Q_LAGS(tab.columns):
        src_day = tab[col].values  # streamflow value == its own day index
        assert np.all(src_day <= t - 1), col


def test_streamflow_lag_k_is_exactly_day_t_minus_k(synthetic_basin):
    tab = build_tabular_features(synthetic_basin.copy())
    t = pd.Series(np.arange(len(synthetic_basin)), index=synthetic_basin.index).loc[tab.index].values
    for col in Q_LAGS(tab.columns):
        k = int(col.rsplit("lag", 1)[1])
        np.testing.assert_array_equal(tab[col].values, t - k, err_msg=col)


def test_weather_features_use_only_days_up_to_t(synthetic_basin):
    tab = build_tabular_features(synthetic_basin.copy())
    t = pd.Series(np.arange(len(synthetic_basin)), index=synthetic_basin.index).loc[tab.index].values
    for j, col in enumerate(DYNAMIC_FEATURES):
        off = 1000.0 * (j + 1)
        for c in [c for c in tab.columns if c.startswith(col + "_")]:
            if c.endswith("_std"):
                continue
            assert np.all(tab[c].values - off <= t + 1e-9), c


def test_target_not_among_features(synthetic_basin):
    tab = build_tabular_features(synthetic_basin.copy())
    assert TARGET_COL not in _feature_cols(tab)


def test_features_invariant_to_future_streamflow(synthetic_basin):
    """Changing Q on day t must not change any feature of row t (no gaps)."""
    base = build_tabular_features(synthetic_basin.copy())
    t = base.index[50]
    pert = synthetic_basin.copy()
    pert.loc[t:, TARGET_COL] += 1e4
    alt = build_tabular_features(pert)
    cols = _feature_cols(base)
    pd.testing.assert_series_equal(base.loc[t, cols], alt.loc[t, cols])


# ------------------------------------------- tabular, after the v1 cleaning
def _with_gap(df, start, length):
    df = df.copy()
    df.loc[df.index[start]:df.index[start + length - 1], TARGET_COL] = np.nan
    return df


@pytest.mark.xfail(strict=True, reason="v1: gap_fill interpolates using the observation AFTER the gap, "
                                       "so streamflow_lag1 on day t can depend on Q_t (AUDIT N3)")
def test_gap_filled_lags_invariant_to_future_streamflow(synthetic_basin):
    gap_day = 99                                  # Q missing on day t-1 only
    t_pos = gap_day + 1
    raw = _with_gap(synthetic_basin, gap_day, 1)
    pert = raw.copy()
    pert.iloc[t_pos:, pert.columns.get_loc(TARGET_COL)] += 1e4   # change Q_t and later
    a = build_tabular_features(clean_basin(raw, "synthetic"))
    b = build_tabular_features(clean_basin(pert, "synthetic"))
    t = synthetic_basin.index[t_pos]
    cols = _feature_cols(a)
    pd.testing.assert_series_equal(a.loc[t, cols], b.loc[t, cols])


@pytest.mark.xfail(strict=True, reason="v1: interpolate(limit=3) also fills the first 3 days of LONGER "
                                       "gaps, contrary to the documented '<=3-day gaps only' rule (AUDIT N3)")
def test_gap_fill_leaves_long_gaps_untouched():
    s = pd.Series(np.arange(30.0), index=pd.date_range("1990-01-01", periods=30, freq="D"))
    s.iloc[10:20] = np.nan                        # 10-day gap
    assert gap_fill(s).iloc[10:20].isna().all()


def test_gap_fill_fills_short_gaps():
    s = pd.Series(np.arange(30.0), index=pd.date_range("1990-01-01", periods=30, freq="D"))
    s.iloc[10:13] = np.nan                        # 3-day gap
    np.testing.assert_allclose(gap_fill(s).iloc[10:13].values, [10, 11, 12])


@pytest.mark.xfail(strict=True, reason="v1: rows with unfilled target gaps are dropped before shift(), so "
                                       "'lag k' is k ROWS back, not k days, across gaps (AUDIT N4)")
def test_lags_are_date_based_across_dropped_rows(synthetic_basin):
    raw = _with_gap(synthetic_basin, 100, 10)     # 10-day gap -> rows dropped
    tab = build_tabular_features(clean_basin(raw, "synthetic"))
    day = pd.Series(np.arange(len(synthetic_basin)), index=synthetic_basin.index)
    for col in Q_LAGS(tab.columns):
        k = int(col.rsplit("lag", 1)[1])
        want = (tab.index - pd.Timedelta(days=k))
        ok = want.isin(synthetic_basin.index)
        expected = synthetic_basin[TARGET_COL].reindex(want).where(
            ~raw[TARGET_COL].reindex(want).isna().values).values
        got = tab[col].values
        both = ok & ~np.isnan(expected)
        np.testing.assert_array_equal(got[both], expected[both], err_msg=col)
        # where day t-k was a dropped gap day, the feature must be NaN/absent
        assert not np.any(np.isfinite(got[ok & np.isnan(expected)])), col


# ------------------------------------------------------------- DL windows
def test_dl_window_uses_only_days_before_target(tmp_path, synthetic_basin):
    pytest.importorskip("torch")
    from src.data.dataset import BasinDataset

    p = tmp_path / "b.parquet"
    synthetic_basin.to_parquet(p)
    seq_len = 30
    ds = BasinDataset(str(p), None, seq_len=seq_len)
    first_col = DYNAMIC_FEATURES[0]
    for i in [0, 5, len(ds) - 1]:
        x, y, _ = ds[i]
        t = int(y.item())                          # target value == its day index
        x_days = x[:, 0].numpy() - 1000.0          # first weather col == 1000 + day
        assert x_days.max() == t - 1 and x_days.min() == t - seq_len, first_col


# ------------------------------------------------------------ config read
@pytest.mark.xfail(condition=locale.getpreferredencoding(False).lower().replace("-", "") != "utf8",
                   strict=True,
                   reason="v1: configs/*.yaml start with a UTF-8 BOM and train_*.py open them with the "
                          "locale codec (cp1252 on this machine), so the FIRST key of every config is "
                          "ignored, e.g. RF n_estimators=100 -> code default 500 (AUDIT N1)")
@pytest.mark.parametrize("name,key", [("rf", "n_estimators"), ("xgb", "n_estimators"),
                                      ("gru", "hidden_size"), ("lstm", "hidden_size"),
                                      ("me_lstm", "static_embed_dim")])
def test_config_first_key_is_read(name, key):
    with open(f"{CONFIGS_DIR}/{name}.yaml") as f:  # exactly as train_*.py does
        cfg = yaml.safe_load(f)
    assert key in cfg
