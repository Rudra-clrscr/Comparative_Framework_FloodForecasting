"""Alignment tests: every model must be scored on the identical basin-days.

The v1 index rules are reproduced here from src/evaluate/evaluate.py (that
module imports torch at import time, so its functions are not imported):
  * DL  (predict_dl_basin + evaluate_all): test parquet rows [SEQ_LEN:]
  * ML  (evaluate_all, RF/XGB blocks):     test *_tabular.parquet after dropna()
Phase 2 replaces these with one common evaluation index; then the xfail
markers below must be removed.
"""
from pathlib import Path

import pandas as pd
import pytest

from src.data.preprocess import build_tabular_features
from src.utils.config import DATA_PROCESSED, SEQ_LEN


def v1_dl_eval_index(seq_df: pd.DataFrame) -> pd.DatetimeIndex:
    return seq_df.index[SEQ_LEN:]


def v1_ml_eval_index(tab_df: pd.DataFrame) -> pd.DatetimeIndex:
    return tab_df.dropna().index


@pytest.fixture
def long_synthetic(synthetic_basin):
    from src.utils.config import DYNAMIC_FEATURES, TARGET_COL
    import numpy as np
    dates = pd.date_range("2005-10-01", periods=900, freq="D", name="date")
    k = np.arange(len(dates), dtype=float)
    df = pd.DataFrame(index=dates)
    for j, c in enumerate(DYNAMIC_FEATURES):
        df[c] = j + np.sin(k / 30)
    df[TARGET_COL] = np.cos(k / 45)
    return df


@pytest.mark.xfail(strict=True, reason="v1: DL is scored from test day 366, trees from day 31 (AUDIT A7)")
def test_eval_index_identical_across_model_families_synthetic(long_synthetic):
    dl = v1_dl_eval_index(long_synthetic)
    ml = v1_ml_eval_index(build_tabular_features(long_synthetic.copy()))
    pd.testing.assert_index_equal(dl, ml)


REAL_BASIN = "camelsaus_225219"


@pytest.mark.skipif(not (Path(DATA_PROCESSED) / "test" / f"{REAL_BASIN}.parquet").exists(),
                    reason="processed data not present")
@pytest.mark.xfail(strict=True, reason="v1: DL and tree models scored on different basin-days (AUDIT A7)")
def test_eval_index_identical_across_model_families_real_basin():
    d = Path(DATA_PROCESSED) / "test"
    dl = v1_dl_eval_index(pd.read_parquet(d / f"{REAL_BASIN}.parquet"))
    ml = v1_ml_eval_index(pd.read_parquet(d / f"{REAL_BASIN}_tabular.parquet"))
    pd.testing.assert_index_equal(dl, ml)


def test_v1_dl_and_ml_indices_differ_by_exactly_the_warmups(long_synthetic):
    """Documents the size of the v1 mismatch on a gap-free series."""
    dl = v1_dl_eval_index(long_synthetic)
    ml = v1_ml_eval_index(build_tabular_features(long_synthetic.copy()))
    assert ml[0] == long_synthetic.index[30]       # lag-30 / roll-30 warm-up
    assert dl[0] == long_synthetic.index[SEQ_LEN]  # 365-day sequence warm-up
    assert dl.isin(ml).all()                       # DL set is a subset of ML set here
