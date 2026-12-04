"""Paths and settings for the v2 pipeline."""
import os
from functools import lru_cache

import pandas as pd
import yaml

from src.utils.config import (
    BASE_DIR, CONFIGS_DIR, DATA_RAW, STATIC_ATTRIBUTES, TARGET_COL,
    TRAIN_START, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END, MAX_NAN_FRACTION,
)

# Environment overrides exist only so a smoke run can write to a separate tree.
DATA_V2 = os.environ.get("FLOOD_V2_DATA", os.path.join(BASE_DIR, "data", "processed_v2"))
META_V2 = os.environ.get("FLOOD_V2_META", os.path.join(BASE_DIR, "data", "metadata_v2"))
RESULTS_V2 = os.environ.get("FLOOD_V2_RESULTS", os.path.join(BASE_DIR, "results", "v2"))
MODELS_V2 = os.path.join(RESULTS_V2, "models")
LOGS_V2 = os.path.join(RESULTS_V2, "logs")

SEQ_LEN = 365
# Inputs may reach back SEQ_LEN-1 days before the first training target.
DATA_START = str((pd.Timestamp(TRAIN_START) - pd.Timedelta(days=SEQ_LEN - 1)).date())
DATA_END = TEST_END

PERIODS = {
    "train": (TRAIN_START, TRAIN_END),
    "val": (VAL_START, VAL_END),
    "test": (TEST_START, TEST_END),
}


def load_yaml(path: str) -> dict:
    """Read YAML tolerating a UTF-8 BOM (fixes AUDIT N1)."""
    with open(path, encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=None)
def v2_settings() -> dict:
    return load_yaml(os.path.join(CONFIGS_DIR, "v2.yaml"))


def model_config(family: str) -> dict:
    return load_yaml(os.path.join(CONFIGS_DIR, f"{family}.yaml"))


def forcing_cols() -> list:
    return list(v2_settings()["inputs"]["forcing"])


def variants() -> dict:
    """name -> (family, use_past_streamflow)"""
    return {k: (v[0], bool(v[1])) for k, v in v2_settings()["variants"].items()}


__all__ = [
    "DATA_V2", "META_V2", "RESULTS_V2", "MODELS_V2", "LOGS_V2", "SEQ_LEN", "DATA_START", "DATA_END",
    "PERIODS", "load_yaml", "v2_settings", "model_config", "forcing_cols", "variants",
    "DATA_RAW", "STATIC_ATTRIBUTES", "TARGET_COL", "MAX_NAN_FRACTION",
]
