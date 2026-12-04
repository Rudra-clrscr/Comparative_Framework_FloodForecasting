"""Diagnose the v1 DL tie (A4) and the validation-test gap (A5); repeat the checks on v2 runs.

Usage (repo root, .venv):
    python scripts/diagnose_dl.py v1 [--max_heldout 500]
    python scripts/diagnose_dl.py v2 [--budget 30] [--seed 42] [--max_heldout 500]

All skill numbers here are NSE, which is invariant to the per-basin affine normalisation, so
v1 is scored in normalised units and data/metadata/basin_stats.pkl is NOT loaded.
v1 checkpoints are read with torch.load(weights_only=True) (tensors only, no code execution).

Basin sample: all training basins of the model(s) + a fixed random sample (seed 42) of
`max_heldout` held-out basins (documented in the outputs).

Per basin and model, writes to results/v2/diagnostics/<tag>_per_basin.csv:
  nse_test, nse_val                     same function (metrics.nse), same basin, two periods
  pred_std_ratio = std(pred)/std(obs);  collapse flag: var ratio < 0.10
  nse_clim, skill_vs_clim = 1 - MSE_model / MSE_climatology
  nse_test_precip_permuted              precipitation shuffled in time (test period, seed 42)
and pairwise across models (per basin): corr of predictions, plus per-basin NSE correlation in
<tag>_pairs.csv. <tag>_summary.csv aggregates; the conclusion is written by hand in README.md.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate.metrics import nse  # noqa: E402
from src.models.gru import GRUModel  # noqa: E402
from src.models.lstm import LSTMModel  # noqa: E402
from src.models.me_lstm import MELSTMModel  # noqa: E402
from src.v2.config_v2 import RESULTS_V2  # noqa: E402  (honours FLOOD_V2_RESULTS for smoke runs)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path(RESULTS_V2) / "diagnostics"
PRECIP = "total_precipitation_sum"


@torch.no_grad()
def predict_windows(model, x, static, pos, seq_len, bs=2048):
    xt = torch.from_numpy(np.nan_to_num(x, nan=0.0).astype(np.float32)).to(DEVICE)
    st = torch.from_numpy(static.astype(np.float32)).to(DEVICE)
    steps = torch.arange(-seq_len + 1, 1, device=DEVICE)
    p = torch.from_numpy(np.asarray(pos)).to(DEVICE)
    out = []
    for i in range(0, len(p), bs):
        q = p[i:i + bs]
        with torch.autocast("cuda", enabled=DEVICE.type == "cuda"):
            out.append(model(xt[q[:, None] + steps], st.expand(len(q), -1)).float())
    return torch.cat(out).cpu().numpy() if out else np.zeros(0)


def per_basin_record(obs, preds: dict, clim, perm_preds: dict, val_obs=None, val_preds=None):
    rec = {}
    for k, p in preds.items():
        rec[f"{k}|nse_test"] = nse(obs, p)
        so = np.std(obs)
        rec[f"{k}|pred_std_ratio"] = float(np.std(p) / so) if so > 0 else np.nan
        mse_c = np.mean((obs - clim) ** 2)
        rec[f"{k}|skill_vs_clim"] = float(1 - np.mean((obs - p) ** 2) / mse_c) if mse_c > 0 else np.nan
        rec[f"{k}|nse_test_precip_permuted"] = nse(obs, perm_preds[k])
        if val_preds is not None:
            rec[f"{k}|nse_val"] = nse(val_obs, val_preds[k])
    rec["nse_clim"] = nse(obs, clim)
    for a, b in itertools.combinations(preds, 2):
        pa, pb = preds[a], preds[b]
        rec[f"corr_pred|{a}~{b}"] = float(np.corrcoef(pa, pb)[0, 1]) if np.std(pa) > 0 and np.std(pb) > 0 else np.nan
    return rec


def summarize(df, models, tag, groups, extra):
    rows = []
    for grp, sub in groups.items():
        d = df[df.basin.isin(sub)]
        for k in models:
            r = dict(group=grp, model=k, n_basins=len(d),
                     nse_test_median=d[f"{k}|nse_test"].median(),
                     nse_test_precip_permuted_median=d[f"{k}|nse_test_precip_permuted"].median(),
                     nse_drop_precip_permuted_median=(d[f"{k}|nse_test"] - d[f"{k}|nse_test_precip_permuted"]).median(),
                     pred_std_ratio_median=d[f"{k}|pred_std_ratio"].median(),
                     frac_basins_pred_var_below_10pct=float((d[f"{k}|pred_std_ratio"] ** 2 < 0.10).mean()),
                     skill_vs_clim_median=d[f"{k}|skill_vs_clim"].median(),
                     frac_basins_worse_than_clim=float((d[f"{k}|skill_vs_clim"] < 0).mean()),
                     nse_clim_median=d["nse_clim"].median())
            if f"{k}|nse_val" in d:
                r["nse_val_median_same_function_same_basins"] = d[f"{k}|nse_val"].median()
            rows.append(r)
    s = pd.DataFrame(rows)
    pairs = []
    for grp, sub in groups.items():
        d = df[df.basin.isin(sub)]
        for a, b in itertools.combinations(models, 2):
            pairs.append(dict(group=grp, pair=f"{a}~{b}",
                              corr_of_per_basin_nse=d[f"{a}|nse_test"].corr(d[f"{b}|nse_test"]),
                              median_corr_of_predictions=d[f"corr_pred|{a}~{b}"].median(),
                              median_abs_nse_diff=(d[f"{a}|nse_test"] - d[f"{b}|nse_test"]).abs().median()))
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / f"{tag}_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / f"{tag}_pairs.csv", index=False)
    (OUT / f"{tag}_meta.json").write_text(json.dumps(extra, indent=2))
    print(s.to_string(index=False))
    print(pd.DataFrame(pairs).to_string(index=False))


# ------------------------------------------------------------------------- v1
def run_v1(max_heldout):
    from src.utils.config import DATA_PROCESSED, DYNAMIC_FEATURES, TARGET_COL
    mdir = ROOT / "results" / "v1" / "metrics"
    models = {}
    for key, cls in [("gru", GRUModel), ("lstm", LSTMModel), ("me_lstm", MELSTMModel)]:
        arch = json.loads((mdir / f"{key}_arch.json").read_text())
        # v1 configs were read with a BOM key (AUDIT N1): the code defaults 256 / 32 were used
        m = (cls(7, 9, 256, 2, 0.4) if key != "me_lstm" else cls(7, 9, 32, 256, 2, 0.4))
        m.load_state_dict(torch.load(mdir / f"{key}_best.pt", map_location=DEVICE, weights_only=True))
        models[key] = m.to(DEVICE).eval()
        assert arch["n_dynamic"] == 7 and arch["n_static"] == 9
    seq = 365
    basins = (ROOT / "data" / "metadata" / "basin_list.txt").read_text().split()
    train = json.loads((ROOT / "results" / "v2" / "audit" / "v1_train_basins_reconstructed.json").read_text())["dl"]
    held = [b for b in basins if b not in set(train)]
    rng = np.random.default_rng(42)
    held = sorted(rng.choice(held, size=min(max_heldout, len(held)), replace=False).tolist())
    static = pd.read_parquet(ROOT / "data" / "metadata" / "static_normalized.parquet")
    P = Path(DATA_PROCESSED)
    recs, pooled_obs, pooled_pred = [], [], {k: [] for k in models}
    for i, b in enumerate(train + held):
        te = pd.read_parquet(P / "test" / f"{b}.parquet")
        va = pd.read_parquet(P / "val" / f"{b}.parquet")
        tr = pd.read_parquet(P / "train" / f"{b}.parquet", columns=[TARGET_COL])
        sv = static.loc[b].values if b in static.index else np.zeros(9)
        x, xv = te[DYNAMIC_FEATURES].values, va[DYNAMIC_FEATURES].values
        pos, posv = np.arange(seq, len(te)), np.arange(seq, len(va))   # v1 protocol (row-based)
        # predict row p from rows p-365 .. p-1 (v1 BasinDataset convention)
        obs, obsv = te[TARGET_COL].values[pos], va[TARGET_COL].values[posv]
        xp = x.copy()
        xp[:, DYNAMIC_FEATURES.index(PRECIP)] = np.random.default_rng(42).permutation(xp[:, DYNAMIC_FEATURES.index(PRECIP)])
        preds, perm, vpred = {}, {}, {}
        for k, m in models.items():
            preds[k] = predict_windows(m, x, sv, pos - 1, seq)
            perm[k] = predict_windows(m, xp, sv, pos - 1, seq)
            vpred[k] = predict_windows(m, xv, sv, posv - 1, seq)
        doy = tr[TARGET_COL].groupby(np.minimum(tr.index.day_of_year, 365)).mean()
        clim = pd.Series(np.minimum(te.index.day_of_year, 365)[pos]).map(doy).values
        rec = per_basin_record(obs, preds, clim, perm, obsv, vpred)
        rec["basin"] = b
        if b in set(train):   # for the v1 validation metric: one NSE pooled over the 30 basins
            pooled_obs.append(obsv)
            for k in models:
                pooled_pred[k].append(vpred[k])
        recs.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(train) + len(held)}", flush=True)
    df = pd.DataFrame(recs)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "v1_per_basin.csv", index=False)
    po = np.concatenate(pooled_obs)
    pooled = {k: nse(po, np.concatenate(v)) for k, v in pooled_pred.items()}
    print("v1 validation metric recomputed (pooled NSE over the 30 training basins):", pooled)
    summarize(df, list(models), "v1", {"train_basins": train, "heldout_sample": held},
              dict(protocol="v1 row-based windows; NSE in normalised units", n_train=len(train),
                   n_heldout_sample=len(held), heldout_sample_seed=42,
                   v1_pooled_val_nse_recomputed=pooled,
                   v1_history_best_val_nse={k: float(pd.read_csv(mdir / f"{k}_history.csv").val_nse.max())
                                            for k in models}))


# ------------------------------------------------------------------------- v2
def run_v2(budget, seed, max_heldout):
    from src.v2.evaluate_v2 import load_models
    from src.v2.features import (climatology, dl_dynamic, eval_mask, load_basin_list, load_frame, load_static,
                                 static_vector, train_mask)
    from src.v2.config_v2 import SEQ_LEN, forcing_cols
    from src.v2.runs import budget_basins, load_runs
    runs = load_runs()
    runs = runs[(runs.budget == budget) & (runs.seed == seed) & runs.family.isin(["gru", "lstm", "me_lstm"])]
    loaded = load_models(runs)
    train = budget_basins(budget)
    held = [b for b in load_basin_list() if b not in set(train)]
    held = sorted(np.random.default_rng(42).choice(held, size=min(max_heldout, len(held)), replace=False).tolist())
    static_df = load_static()
    pi = forcing_cols().index(PRECIP)
    recs = []
    for i, b in enumerate(train + held):
        df = load_frame(b)
        m, mv = eval_mask(df, "test"), train_mask(df, "val")
        pos, posv = np.flatnonzero(m), np.flatnonzero(mv)
        if len(pos) < 30 or len(posv) < 30:
            continue
        sv = static_vector(static_df, b, 9)
        obs, obsv = df["q_norm"].values[pos], df["q_norm"].values[posv]
        clim_mm = climatology(df)
        st = df["q_obs"].loc[(df.index >= "1980-10-01") & (df.index <= "2000-09-30")]
        clim = (clim_mm[pos] - st.mean()) / (st.std() or 1.0)   # same affine map as q_norm (train stats)
        preds, perm, vpred = {}, {}, {}
        for r, model, _ in loaded:
            x = dl_dynamic(df, bool(r.ar))
            xp = x.copy()
            xp[:, pi] = np.random.default_rng(42).permutation(xp[:, pi])
            preds[r.variant] = predict_windows(model, x, sv, pos, SEQ_LEN)
            perm[r.variant] = predict_windows(model, xp, sv, pos, SEQ_LEN)
            vpred[r.variant] = predict_windows(model, x, sv, posv, SEQ_LEN)
        rec = per_basin_record(obs, preds, clim, perm, obsv, vpred)
        rec["basin"] = b
        recs.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(train) + len(held)}", flush=True)
    df = pd.DataFrame(recs)
    tag = f"v2_N{budget}_s{seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{tag}_per_basin.csv", index=False)
    summarize(df, [r.variant for r, _, _ in loaded], tag, {"train_basins": train, "heldout_sample": held},
              dict(protocol="v2 common evaluation set; NSE in normalised units", budget=budget, seed=seed,
                   n_heldout_sample=len(held), heldout_sample_seed=42))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["v1", "v2"])
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_heldout", type=int, default=500)
    a = ap.parse_args()
    run_v1(a.max_heldout) if a.which == "v1" else run_v2(a.budget, a.seed, a.max_heldout)
