"""Train RF / XGBoost variants on a shared basin list (equal-data budget).

Usage: python -m src.v2.train_trees --budget 30 [--variants rf_forcing,xgb_ar] [--seed 42]
Writes results/v2/models/<variant>_N<budget>_s<seed>.{joblib,ubj} and appends to
results/v2/runs.csv. Training time = wall clock of .fit() only (feature construction excluded).
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.v2.config_v2 import MODELS_V2, RESULTS_V2, model_config, v2_settings, variants
from src.v2.features import (load_basin_list, load_frame, load_static, static_vector,
                             tabular_features, train_mask)
from src.v2.runs import append_run, budget_basins


def build_matrix(basins, ar: bool, period: str, static_df, data_dir=None):
    Xs, ys = [], []
    names = list(static_df.columns)
    for b in basins:
        df = load_frame(b) if data_dir is None else load_frame(b, data_dir)
        X = tabular_features(df, static_vector(static_df, b, len(names)), ar, names)
        m = train_mask(df, period)
        Xs.append(X.loc[m])
        ys.append(df.loc[m, "q_norm"].to_numpy(np.float32))
    return pd.concat(Xs), np.concatenate(ys)


def gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def fit_rf(X, y, seed):
    c = model_config("rf")
    m = RandomForestRegressor(n_estimators=c["n_estimators"], max_depth=c["max_depth"],
                              min_samples_leaf=c["min_samples_leaf"], max_features=c["max_features"],
                              n_jobs=c.get("n_jobs", -1), random_state=seed)
    t0 = time.perf_counter()
    m.fit(X, y)
    return m, time.perf_counter() - t0, {"n_estimators": c["n_estimators"]}


def fit_xgb(X, y, Xv, yv, seed):
    c = model_config("xgb")
    device = "cuda" if gpu_available() else "cpu"
    m = XGBRegressor(n_estimators=c["n_estimators"], learning_rate=c["learning_rate"],
                     max_depth=c["max_depth"], subsample=c["subsample"],
                     colsample_bytree=c["colsample_bytree"], early_stopping_rounds=c["early_stopping_rounds"],
                     tree_method="hist", device=device, random_state=seed, verbosity=0)
    t0 = time.perf_counter()
    m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    return m, time.perf_counter() - t0, {"n_estimators_cap": c["n_estimators"],
                                          "best_iteration": int(m.best_iteration), "train_device": device}


def main(budget: int, which=None, seed: int = 42):
    allv = {k: v for k, v in variants().items() if v[0] in ("rf", "xgb")}
    which = which or list(allv)
    basins = budget_basins(budget)
    static_df = load_static()
    Path(MODELS_V2).mkdir(parents=True, exist_ok=True)
    cache = {}
    for name in which:
        fam, ar = allv[name]
        if ar not in cache:
            t0 = time.perf_counter()
            X, y = build_matrix(basins, ar, "train", static_df)
            Xv, yv = build_matrix(basins, ar, "val", static_df)
            cache[ar] = (X, y, Xv, yv)
            print(f"[{'ar' if ar else 'forcing'}] features: train {X.shape}, val {Xv.shape} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        X, y, Xv, yv = cache[ar]
        tag = f"{name}_N{budget}_s{seed}"
        if fam == "rf":
            m, secs, extra = fit_rf(X, y, seed)
            path = Path(MODELS_V2) / f"{tag}.joblib"
            joblib.dump(m, path)
        else:
            m, secs, extra = fit_xgb(X, y, Xv, yv, seed)
            path = Path(MODELS_V2) / f"{tag}.ubj"
            m.save_model(path)
        Path(MODELS_V2, f"{tag}.features.txt").write_text("\n".join(X.columns))
        append_run(dict(variant=name, family=fam, ar=ar, budget=budget, seed=seed, model_path=str(path),
                        train_time_s=secs, n_train_rows=len(X), n_val_rows=len(Xv),
                        n_features=X.shape[1], **extra))
        print(f"{tag}: fit {secs:.1f}s {extra}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--seed", type=int, default=v2_settings()["seed"])
    a = ap.parse_args()
    main(a.budget, a.variants.split(",") if a.variants else None, a.seed)
