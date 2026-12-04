"""Shared pytest setup.

- Puts the repo root on sys.path so `import src...` works from any cwd.
- `src.data.preprocess` imports `src.utils.seed`, which imports torch. The pure
  functions tested here (gap_fill, clean_basin, build_tabular_features) do not
  use torch, so when torch is not installed we register a minimal stand-in for
  `src.utils.seed` only. Tests that really need torch use
  `pytest.importorskip("torch")` and are skipped instead.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if importlib.util.find_spec("torch") is None and "src.utils.seed" not in sys.modules:
    _stub = types.ModuleType("src.utils.seed")

    def _set_seed(seed: int = 42) -> None:  # numpy/random only; torch absent
        import random
        random.seed(seed)
        np.random.seed(seed)

    _stub.set_seed = _set_seed
    sys.modules["src.utils.seed"] = _stub


@pytest.fixture
def synthetic_basin():
    """Contiguous daily frame inside the training period with traceable values.

    streamflow on date d = d's ordinal day index (0, 1, 2, ...), so any feature
    value can be mapped back to the date it came from. Weather columns are
    distinct affine functions of the same index.
    """
    from src.utils.config import DYNAMIC_FEATURES, TARGET_COL

    dates = pd.date_range("1990-01-01", periods=200, freq="D", name="date")
    k = np.arange(len(dates), dtype=float)
    df = pd.DataFrame(index=dates)
    for j, col in enumerate(DYNAMIC_FEATURES):
        df[col] = 1000.0 * (j + 1) + k
    df[TARGET_COL] = k
    return df
