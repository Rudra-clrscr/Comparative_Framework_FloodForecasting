"""Run registry and shared basin lists for v2."""
import csv
import os
from pathlib import Path
from typing import List

import pandas as pd

from src.v2.config_v2 import RESULTS_V2, v2_settings
from src.v2.features import load_basin_list, training_basins

RUNS_CSV = os.path.join(RESULTS_V2, "runs.csv")
RUN_FIELDS = ["variant", "family", "ar", "budget", "seed", "model_path", "train_time_s", "n_train_rows",
              "n_val_rows", "n_features", "n_estimators", "n_estimators_cap", "best_iteration",
              "train_device", "epochs_run", "best_epoch", "best_val_nse", "n_params"]


def budget_file(budget: int) -> Path:
    return Path(RESULTS_V2) / f"train_basins_N{budget}.txt"


def budget_basins(budget: int) -> List[str]:
    """Shared, persisted basin list for a budget; created once, then always re-read."""
    p = budget_file(budget)
    if p.exists():
        return [l.strip() for l in p.read_text().splitlines() if l.strip()]
    basins = training_basins(load_basin_list(), budget, v2_settings()["seed"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(basins))
    # one file per model family as required by context.md 4.1 (identical by construction)
    for fam in ["rf", "xgb", "gru", "lstm", "me_lstm"]:
        Path(RESULTS_V2, f"train_basins_N{budget}_{fam}.txt").write_text("\n".join(basins))
    return basins


def append_run(row: dict) -> None:
    Path(RUNS_CSV).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(RUNS_CSV).exists()
    with open(RUNS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def load_runs() -> pd.DataFrame:
    if not Path(RUNS_CSV).exists():
        return pd.DataFrame(columns=RUN_FIELDS)
    df = pd.read_csv(RUNS_CSV)
    # keep the latest entry for each (variant, budget, seed)
    return df.drop_duplicates(["variant", "budget", "seed"], keep="last").reset_index(drop=True)
