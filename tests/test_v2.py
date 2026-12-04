"""Tests for the v2 pipeline: leakage, alignment, baselines, config reading, new metrics.

Convention under test: forcing may enter from days <= t, streamflow only from days <= t-1,
and every model + both baselines are scored on one common evaluation set.
"""
import numpy as np
import pandas as pd
import pytest

from src.evaluate.metrics import kge_2012, peak_timing_error, score_basin
from src.v2 import features as F
from src.v2.config_v2 import DATA_START, DATA_END, SEQ_LEN, forcing_cols, load_yaml, model_config
from src.v2.preprocess_v2 import build_basin_frame

FC = forcing_cols()
T_DAY = pd.Timestamp("2008-06-15")          # a test-period target day


def _raw(gaps=()):
    idx = pd.date_range("1979-01-01", DATA_END, freq="D", name="date")
    k = np.arange(len(idx), dtype=float)
    raw = pd.DataFrame(index=idx)
    for j, c in enumerate(FC):
        raw[c] = np.sin(k / (20 + 7 * j)) + 0.01 * j * k / len(k)
    raw["streamflow"] = 2.0 + np.sin(k / 45) + 0.5 * np.cos(k / 9)
    for start, n in gaps:
        raw.loc[pd.Timestamp(start):pd.Timestamp(start) + pd.Timedelta(days=n - 1), "streamflow"] = np.nan
    return raw


def _frame(raw):
    df, stats, reason = build_basin_frame(raw, FC, 3, 3)
    assert df is not None, reason
    return df, stats


GAPS = [((T_DAY - pd.Timedelta(days=1)).date(), 1),       # Q_{t-1} missing
        ((T_DAY - pd.Timedelta(days=12)).date(), 10)]      # long gap within the lag range


# ------------------------------------------------------------------ preprocessing
def test_continuous_daily_index_and_no_target_interpolation():
    raw = _raw(GAPS)
    df, _ = _frame(raw)
    assert df.index[0] == pd.Timestamp(DATA_START) and df.index[-1] == pd.Timestamp(DATA_END)
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    missing = raw["streamflow"].reindex(df.index).isna()
    assert df.loc[missing, "q_obs"].isna().all()            # targets never filled


def test_q_in_is_last_observation_at_or_before_t_minus_1():
    raw = _raw(GAPS)
    df, _ = _frame(raw)
    q = raw["streamflow"].reindex(df.index)
    t = T_DAY
    assert np.isnan(q.loc[t - pd.Timedelta(days=1)])
    assert df.loc[t, "q_in"] == pytest.approx(q.loc[t - pd.Timedelta(days=2)])
    assert df.loc[t, "q_in_missing"] == 1.0
    t2 = T_DAY + pd.Timedelta(days=5)
    assert df.loc[t2, "q_in"] == pytest.approx(q.loc[t2 - pd.Timedelta(days=1)])
    assert df.loc[t2, "q_in_missing"] == 0.0


def test_stats_from_training_period_only():
    raw = _raw()
    raw.loc["2005-10-01":, "streamflow"] += 100.0           # test-period shift must not move stats
    _, s1 = _frame(raw)
    _, s0 = _frame(_raw())
    assert s1["q_mean"] == pytest.approx(s0["q_mean"]) and s1["q_std"] == pytest.approx(s0["q_std"])


# ------------------------------------------------------------------------ leakage
@pytest.mark.parametrize("gaps", [(), GAPS], ids=["no_gaps", "with_gaps"])
@pytest.mark.parametrize("ar", [False, True], ids=["forcing", "ar"])
def test_tree_features_invariant_to_future_streamflow(gaps, ar):
    raw = _raw(gaps)
    pert = raw.copy()
    pert.loc[T_DAY:, "streamflow"] += 1e3                    # change Q_t and every later day
    a, _ = _frame(raw)
    b, _ = _frame(pert)
    # normalisation stats come from the training period, so they are unchanged
    xa = F.tabular_features(a, None, ar).loc[T_DAY]
    xb = F.tabular_features(b, None, ar).loc[T_DAY]
    pd.testing.assert_series_equal(xa, xb)


@pytest.mark.parametrize("gaps", [(), GAPS], ids=["no_gaps", "with_gaps"])
def test_dl_inputs_invariant_to_future_streamflow(gaps):
    raw = _raw(gaps)
    pert = raw.copy()
    pert.loc[T_DAY:, "streamflow"] += 1e3
    a, _ = _frame(raw)
    b, _ = _frame(pert)
    p = a.index.get_loc(T_DAY)
    wa = F.dl_dynamic(a, True)[p - SEQ_LEN + 1:p + 1]
    wb = F.dl_dynamic(b, True)[p - SEQ_LEN + 1:p + 1]
    np.testing.assert_array_equal(wa, wb)


def test_features_invariant_to_future_forcing():
    raw = _raw()
    pert = raw.copy()
    pert.loc[T_DAY + pd.Timedelta(days=1):, FC] += 50.0
    a, _ = _frame(raw)
    b, _ = _frame(pert)
    pd.testing.assert_series_equal(F.tabular_features(a, None, True).loc[T_DAY],
                                   F.tabular_features(b, None, True).loc[T_DAY])
    p = a.index.get_loc(T_DAY)
    np.testing.assert_array_equal(F.dl_dynamic(a, True)[p - SEQ_LEN + 1:p + 1],
                                  F.dl_dynamic(b, True)[p - SEQ_LEN + 1:p + 1])


def test_same_day_forcing_is_used():
    """Convention check: forcing on day t IS an input (both families)."""
    raw = _raw()
    pert = raw.copy()
    pert.loc[T_DAY, FC[0]] += 50.0
    a, _ = _frame(raw)
    b, _ = _frame(pert)
    assert F.tabular_features(a, None, False).loc[T_DAY, FC[0]] != F.tabular_features(b, None, False).loc[T_DAY, FC[0]]
    p = a.index.get_loc(T_DAY)
    assert F.dl_dynamic(a, False)[p, 0] != F.dl_dynamic(b, False)[p, 0]


def test_tree_streamflow_lag_k_is_calendar_day_t_minus_k():
    df, stats = _frame(_raw(GAPS))
    X = F.tabular_features(df, None, True)
    qn = df["q_norm"]
    for k in [1, 2, 3, 7, 14, 30]:
        src = T_DAY + pd.Timedelta(days=30) - pd.Timedelta(days=k)
        t = T_DAY + pd.Timedelta(days=30)
        if not np.isnan(qn.loc[src]):
            assert X.loc[t, f"q_lag{k}"] == pytest.approx(qn.loc[src], abs=1e-6), k


def test_dl_window_ends_on_target_day():
    df, _ = _frame(_raw())
    x = F.dl_dynamic(df, True)
    p = df.index.get_loc(T_DAY)
    win = x[p - SEQ_LEN + 1:p + 1]
    assert win.shape == (SEQ_LEN, len(FC) + 2)
    # q_in channel on the last window day holds Q_{t-1} (normalised), never Q_t
    assert win[-1, len(FC)] == pytest.approx(df.loc[T_DAY - pd.Timedelta(days=1), "q_norm"], abs=1e-6)


def test_dl_window_torch_gather_matches_slicing():
    torch = pytest.importorskip("torch")
    from src.v2.train_dl_v2 import WindowStore
    df, _ = _frame(_raw(GAPS))
    store = WindowStore([df], [np.zeros(9, np.float32)], True, device=torch.device("cpu"))
    p = df.index.get_loc(T_DAY)
    x, s, y = store.batch(torch.tensor([p]), torch.tensor([0]))
    np.testing.assert_allclose(x[0].numpy(), np.nan_to_num(F.dl_dynamic(df, True)[p - SEQ_LEN + 1:p + 1]))
    assert y.item() == pytest.approx(df.loc[T_DAY, "q_norm"])


# ---------------------------------------------------------------------- alignment
def test_common_eval_set_is_predictable_by_every_model_and_baseline():
    df, _ = _frame(_raw(GAPS))
    m = F.eval_mask(df, "test")
    assert m.sum() > 0
    for ar in (False, True):
        X = F.tabular_features(df, np.zeros(9, np.float32), ar)
        forcing_part = [c for c in X.columns if not c.startswith("q_")]
        assert X.loc[m, forcing_part].notna().all().all()
        x = F.dl_dynamic(df, ar)
        for p in np.flatnonzero(m)[[0, -1]]:
            assert np.isfinite(x[p - SEQ_LEN + 1:p + 1]).all()
    assert np.isfinite(F.persistence(df)[m]).all()
    assert np.isfinite(F.climatology(df)[m]).all()
    assert df["q_obs"].values[m].min() >= 0


def test_eval_set_excludes_unobserved_targets_and_includes_first_test_day():
    df, _ = _frame(_raw(GAPS))
    m = F.eval_mask(df, "test")
    assert not m[df.index.get_loc(T_DAY - pd.Timedelta(days=1))]       # Q missing -> not scored
    assert m[df.index.get_loc(pd.Timestamp("2005-10-01"))]             # no 365-day loss (warm-up from val)
    assert not m[df.index < pd.Timestamp("2005-10-01")].any()


# ---------------------------------------------------------------------- baselines
def test_persistence_is_previous_day_flow():
    df, _ = _frame(_raw())
    p = df.index.get_loc(T_DAY)
    assert F.persistence(df)[p] == pytest.approx(df["q_obs"].iloc[p - 1])


def test_climatology_uses_training_period_only():
    raw = _raw()
    pert = raw.copy()
    pert.loc["2000-10-01":, "streamflow"] += 100.0
    a, _ = _frame(raw)
    b, _ = _frame(pert)
    m = F.eval_mask(a, "test")
    np.testing.assert_allclose(F.climatology(a)[m], F.climatology(b)[m])


def test_shared_training_basins_are_deterministic():
    basins = [f"b{i:03d}" for i in range(100)]
    assert F.training_basins(basins, 10, 42) == F.training_basins(basins, 10, 42)
    assert len(set(F.training_basins(basins, 10, 42))) == 10


# ------------------------------------------------------------------------- config
@pytest.mark.parametrize("name,key,val", [("rf", "n_estimators", 100), ("xgb", "n_estimators", 500),
                                          ("gru", "hidden_size", 256), ("me_lstm", "static_embed_dim", 32)])
def test_v2_config_reader_handles_bom(name, key, val):
    assert model_config(name)[key] == val


# ------------------------------------------------------------------------ metrics
def _hydro(n, peaks, h=10.0):
    q = np.ones(n)
    for p in peaks:
        for d in range(-3, 4):
            q[p + d] = max(q[p + d], 1 + h * (1 - abs(d) / 4))
    return q


def test_peak_timing_error_two_day_lag():
    obs = _hydro(600, [100, 300, 500])
    sim = _hydro(600, [102, 302, 502])
    err, n = peak_timing_error(obs, sim, np.ones(600, bool))
    assert n == 3 and err == pytest.approx(2.0)


def test_peak_timing_error_capped_by_window():
    obs = _hydro(600, [100, 300, 500])
    sim = _hydro(600, [130, 330, 530])                     # no simulated peak within +-3 days
    err, n = peak_timing_error(obs, sim, np.ones(600, bool), window=3)
    assert n == 3 and err <= 3


def test_peak_timing_ignores_invalid_days():
    obs = _hydro(600, [100, 300, 500])
    valid = np.ones(600, bool)
    valid[295:306] = False
    err, n = peak_timing_error(obs, obs, valid)
    assert n == 2 and err == 0.0


def test_kge_2012_perfect_and_score_basin_keys():
    rng = np.random.default_rng(1)
    o = rng.gamma(2, 2, 400) + 0.1
    assert kge_2012(o, o) == pytest.approx(1.0)
    sc = score_basin(o, o, np.ones(400, bool))
    assert sc["NSE"] == pytest.approx(1.0) and sc["PBIAS_HF"] == pytest.approx(0.0) and sc["n_eval"] == 400
