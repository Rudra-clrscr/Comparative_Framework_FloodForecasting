"""Score every trained v2 run and both baselines on the common evaluation set.

Usage: python -m src.v2.evaluate_v2 [--limit N] [--basins_file f]   (then summary is written)
       python -m src.v2.evaluate_v2 --summary_only

Outputs (results/v2/):
  per_basin_metrics.csv  one row per (basin, model run) incl. baselines (budget = 0)
  eval_set_sizes.csv     size of the common evaluation set per basin
  summary.csv            per budget x basin group (train / heldout / all) x variant
  dl_seeds.csv           per-seed medians for the DL variants
  hydrograph_data.parquet  obs + all predictions for 3 held-out basins at the 10/50/90th
                           percentile of persistence NSE (model-neutral choice)
"""
import argparse
import hashlib
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.amp import autocast
from xgboost import XGBRegressor

from src.evaluate.metrics import score_basin
from src.v2.config_v2 import RESULTS_V2, SEQ_LEN, v2_settings
from src.v2.features import (climatology, denorm, dl_dynamic, eval_mask, load_basin_list, load_frame,
                             load_static, load_stats, persistence, static_vector, tabular_features)
from src.v2.runs import budget_file, load_runs
from src.v2.train_dl_v2 import N_STATIC, build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path(RESULTS_V2)


def load_models(runs: pd.DataFrame):
    models = []
    for r in runs.itertuples():
        if r.family == "rf":
            m = joblib.load(r.model_path)
        elif r.family == "xgb":
            m = XGBRegressor()
            m.load_model(r.model_path)
            m.set_params(device="cpu")
        else:
            m = build_model(r.family, int(r.n_features)).to(DEVICE)
            m.load_state_dict(torch.load(r.model_path, map_location=DEVICE, weights_only=True))
            m.eval()
        feats = None
        fp = Path(str(r.model_path).rsplit(".", 1)[0] + ".features.txt")
        if fp.exists():
            feats = fp.read_text().splitlines()
        models.append((r, m, feats))
    return models


@torch.no_grad()
def dl_predict(model, x_np, static_np, pos, batch_size):
    x = torch.from_numpy(np.nan_to_num(x_np, nan=0.0)).to(DEVICE)
    s = torch.from_numpy(static_np).to(DEVICE)
    steps = torch.arange(-SEQ_LEN + 1, 1, device=DEVICE)
    p = torch.from_numpy(pos).to(DEVICE)
    out = []
    for i in range(0, len(p), batch_size):
        q = p[i:i + batch_size]
        with autocast("cuda", enabled=DEVICE.type == "cuda"):
            out.append(model(x[q[:, None] + steps], s.expand(len(q), -1)).float())
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


def predict_basin(basin, df, models, static_df, stats_row, ebs):
    """Return dict run_key -> full-length simulated series in mm/day (NaN off the eval set)."""
    m = eval_mask(df, "test")
    pos = np.flatnonzero(m)
    sims = {("persistence", 0, 0): persistence(df), ("climatology", 0, 0): climatology(df)}
    svec = static_vector(static_df, basin, N_STATIC)
    tab = {}
    for r, model, feats in models:
        full = np.full(len(df), np.nan)
        if len(pos):
            if r.family in ("rf", "xgb"):
                if r.ar not in tab:
                    tab[r.ar] = tabular_features(df, svec, bool(r.ar), list(static_df.columns))
                X = tab[r.ar].iloc[pos]
                if feats:
                    X = X[feats]
                pn = model.predict(X)
            else:
                pn = dl_predict(model, dl_dynamic(df, bool(r.ar)), svec, pos, ebs)
            full[pos] = denorm(pn.astype(np.float64), stats_row)
        sims[(r.variant, int(r.budget), int(r.seed))] = full
    return m, sims


CHUNK = 100   # basins per checkpoint file


def _runs_fingerprint(runs: pd.DataFrame) -> str:
    """Identity of the scored model set: chunks from a different set of runs are never mixed in."""
    parts = []
    for r in runs.sort_values(["variant", "budget", "seed"]).itertuples():
        p = Path(r.model_path)
        parts.append(f"{r.variant}|{r.budget}|{r.seed}|{p.name}|{p.stat().st_size}|{int(p.stat().st_mtime)}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def sample_basins(basins, n_heldout, seed):
    """All training basins (of every budget) + the first n_heldout basins of a seeded permutation of the
    remaining ones. The permutation does not depend on n_heldout, so a larger n_heldout extends the sample
    (and the chunk checkpoints are reused)."""
    train = set()
    for f in OUT.glob("train_basins_N*.txt"):
        if f.stem.count("_") == 2:          # train_basins_N30.txt, not the per-family copies
            train |= set(f.read_text().split())
    tr = [b for b in basins if b in train]
    held = [b for b in basins if b not in train]
    perm = np.random.default_rng(seed).permutation(len(held))
    return tr + [held[i] for i in perm[:n_heldout]]


def evaluate(limit=None, basins=None, fresh=False, n_heldout=None):
    """Scores basins in chunks of CHUNK; each chunk is written to <results>/eval_chunks/ as soon as it is done,
    so an interrupted run resumes where it stopped (only if the trained-run set is unchanged)."""
    s = v2_settings()
    mset = s["metrics"]
    ebs = s["dl_training"]["eval_batch_size"]
    runs = load_runs()
    models = load_models(runs)
    print(f"Loaded {len(models)} runs: {sorted(set(runs.variant))}", flush=True)
    static_df, stats = load_static(), load_stats()
    basins = basins or load_basin_list()
    if limit:
        basins = basins[:limit]
    if n_heldout is not None:
        basins = sample_basins(basins, n_heldout, s["seed"])
        pd.Series(basins, name="basin").to_csv(OUT / "eval_basins.csv", index=False)
        print(f"Evaluation sample: all training basins + {n_heldout} held-out basins "
              f"(numpy default_rng({s['seed']}) permutation) = {len(basins)} basins", flush=True)

    cdir = OUT / "eval_chunks"
    fp = _runs_fingerprint(runs)
    man = cdir / "fingerprint.txt"
    if cdir.exists() and (fresh or not man.exists() or man.read_text().strip() != fp):
        old = sorted(cdir.glob("*.parquet"))
        if old:
            stale = OUT / f"eval_chunks_stale_{time.strftime('%Y%m%d_%H%M%S')}"
            cdir.rename(stale)
            print(f"Existing chunks do not match the current runs (or --fresh); moved to {stale}", flush=True)
    cdir.mkdir(parents=True, exist_ok=True)
    man.write_text(fp)

    done = set()
    for f in cdir.glob("sizes_*.parquet"):
        done |= set(pd.read_parquet(f).basin)
    todo = [b for b in basins if b not in done]
    print(f"Resuming: {len(done)} basins already scored, {len(todo)} to go", flush=True)

    t0 = time.time()
    n_runs = len(models) + 2
    for c0 in range(0, len(todo), CHUNK):
        rows, sizes = [], []
        chunk = todo[c0:c0 + CHUNK]
        for b in chunk:
            df = load_frame(b)
            m, sims = predict_basin(b, df, models, static_df, stats.loc[b], ebs)
            obs = df["q_obs"].to_numpy(np.float64)
            sizes.append((b, int(m.sum()), str(df.index[m].min().date()) if m.any() else ""))
            for (variant, budget, seed), sim in sims.items():
                sc = score_basin(obs, sim, m, mset["pbias_hf_quantile"], mset["peak_window_days"],
                                 mset["peak_min_distance_days"])
                rows.append(dict(basin=b, variant=variant, budget=budget, seed=seed, **sc))
        tag = f"{time.strftime('%Y%m%d%H%M%S')}_{c0:05d}"
        # metrics first, sizes last: a chunk counts as done only once its sizes file exists
        pd.DataFrame(rows).to_parquet(cdir / f"metrics_{tag}.parquet", index=False)
        pd.DataFrame(sizes, columns=["basin", "n_eval", "first_eval_date"]).to_parquet(
            cdir / f"sizes_{tag}.parquet", index=False)
        k = c0 + len(chunk)
        el = time.time() - t0
        print(f"  {len(done) + k}/{len(basins)} basins ({k} this session), {el:.0f}s, "
              f"eta {el / k * (len(todo) - k) / 60:.0f} min", flush=True)

    sizes_files = sorted(cdir.glob("sizes_*.parquet"))
    ok_tags = {f.name[len("sizes_"):] for f in sizes_files}
    per = pd.concat([pd.read_parquet(f) for f in sorted(cdir.glob("metrics_*.parquet"))
                     if f.name[len("metrics_"):] in ok_tags], ignore_index=True)
    sz = pd.concat([pd.read_parquet(f) for f in sizes_files], ignore_index=True)
    keep = set(basins)
    per = per[per.basin.isin(keep)].drop_duplicates(["basin", "variant", "budget", "seed"], keep="last")
    sz = sz[sz.basin.isin(keep)].drop_duplicates("basin", keep="last")
    assert len(sz) == len(basins), f"{len(sz)} of {len(basins)} basins scored"
    assert len(per) == len(basins) * n_runs, f"{len(per)} rows, expected {len(basins) * n_runs}"
    order = {b: i for i, b in enumerate(basins)}
    per = per.sort_values(["basin", "budget", "variant", "seed"], key=lambda c: c.map(order) if c.name == "basin" else c)
    sz = sz.sort_values("basin", key=lambda c: c.map(order))
    per.to_csv(OUT / "per_basin_metrics.csv", index=False)
    sz.to_csv(OUT / "eval_set_sizes.csv", index=False)
    print(f"Scored {len(basins)} basins x {n_runs} runs ({time.time() - t0:.0f}s this session)", flush=True)
    save_hydrographs(per, models, static_df, stats, ebs)
    summarize(per)


def save_hydrographs(per, models, static_df, stats, ebs):
    p = per[per.variant == "persistence"].dropna(subset=["NSE"])
    held = set(p.basin)
    for bud in sorted(set(per.budget) - {0}):
        if budget_file(bud).exists():
            held -= set(budget_file(bud).read_text().split())
    p = p[p.basin.isin(held)].sort_values("NSE").reset_index(drop=True)
    if len(p) < 3:
        return
    picks = [p.basin.iloc[int(q * (len(p) - 1))] for q in (0.1, 0.5, 0.9)]
    frames = []
    for b in picks:
        df = load_frame(b)
        m, sims = predict_basin(b, df, models, static_df, stats.loc[b], ebs)
        d = pd.DataFrame({"date": df.index[m], "basin": b, "obs": df["q_obs"].values[m]})
        for (v, bud, sd), sim in sims.items():
            d[f"{v}|N{bud}|s{sd}"] = sim[m]
        frames.append(d)
    pd.concat(frames).to_parquet(OUT / "hydrograph_data.parquet")
    Path(OUT / "hydrograph_basins.txt").write_text(
        "selection: held-out basins at the 10th/50th/90th percentile of persistence NSE\n" + "\n".join(picks))


def _iqr(x):
    x = x.dropna()
    return float(np.subtract(*np.percentile(x, [75, 25]))) if len(x) else np.nan


def summarize(per: pd.DataFrame = None):
    per = per if per is not None else pd.read_csv(OUT / "per_basin_metrics.csv")
    runs = load_runs()
    fam = dict(zip(runs.variant, runs.family))
    pers = per[per.variant == "persistence"].set_index("basin")["NSE"]
    budgets = sorted(b for b in per.budget.unique() if b != 0)
    seed_rows = []
    for bud in budgets:
        train = set(budget_file(bud).read_text().split()) if budget_file(bud).exists() else set()
        sub = per[(per.budget == bud) | (per.budget == 0)]
        for (variant, seed), g in sub.groupby(["variant", "seed"]):
            g = g.set_index("basin")
            for grp, gg in [("train", g[g.index.isin(train)]), ("heldout", g[~g.index.isin(train)]), ("all", g)]:
                beats = (gg["NSE"] > pers.reindex(gg.index)).mean() if variant != "persistence" else np.nan
                seed_rows.append(dict(
                    budget=bud, group=grp, variant=variant, seed=seed,
                    family=fam.get(variant, "baseline"),
                    inputs="baseline" if variant in ("persistence", "climatology") else
                    ("past_streamflow" if variant.endswith("_ar") else "forcing_only"),
                    n_basins=len(gg), n_nan_nse=int(gg["NSE"].isna().sum()),
                    NSE_median=gg["NSE"].median(), NSE_IQR=_iqr(gg["NSE"]),
                    KGE_median=gg["KGE"].median(), KGE_IQR=_iqr(gg["KGE"]),
                    KGE_2012_median=gg["KGE_2012"].median(),
                    r_median=gg["r"].median(), alpha_median=gg["alpha"].median(), beta_median=gg["beta"].median(),
                    PBIAS_HF_median=gg["PBIAS_HF"].median(), n_basins_pbias_hf=int(gg["PBIAS_HF"].notna().sum()),
                    MPTE_median=gg["MPTE"].median(), n_basins_mpte=int(gg["MPTE"].notna().sum()),
                    frac_basins_nse_above_persistence=beats))
    sd = pd.DataFrame(seed_rows)
    dl = sd[sd.family.isin(["gru", "lstm", "me_lstm"])]
    dl.to_csv(OUT / "dl_seeds.csv", index=False)
    keys = ["budget", "group", "variant", "family", "inputs"]
    num = [c for c in sd.columns if c not in keys + ["seed"]]
    agg = sd.groupby(keys)[num].mean().reset_index()
    agg["n_seeds"] = sd.groupby(keys)["seed"].nunique().values
    for c in ["NSE_median", "KGE_median"]:
        agg[c + "_sd_across_seeds"] = sd.groupby(keys)[c].std().values
        agg[c + "_min_seed"] = sd.groupby(keys)[c].min().values
        agg[c + "_max_seed"] = sd.groupby(keys)[c].max().values
    tt = runs.groupby(["variant", "budget"])["train_time_s"].mean().rename("train_time_s_mean_over_seeds")
    agg = agg.merge(tt, left_on=["variant", "budget"], right_index=True, how="left")
    order = {"persistence": 0, "climatology": 1}
    agg["_o"] = agg.variant.map(lambda v: order.get(v, 2))
    agg = agg.sort_values(["budget", "group", "_o", "inputs", "variant"]).drop(columns="_o")
    agg.to_csv(OUT / "summary.csv", index=False)
    print(agg[agg.group == "heldout"][["budget", "variant", "n_seeds", "n_basins", "NSE_median",
                                       "NSE_median_sd_across_seeds", "KGE_median", "PBIAS_HF_median",
                                       "MPTE_median"]].to_string(index=False))
    return agg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--basins_file", default=None)
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore existing eval_chunks and start over")
    ap.add_argument("--n_heldout", type=int, default=None,
                    help="score all training basins + this many randomly drawn (seed from config) held-out basins")
    a = ap.parse_args()
    if a.summary_only:
        summarize()
    else:
        bl = Path(a.basins_file).read_text().split() if a.basins_file else None
        evaluate(a.limit, bl, a.fresh, a.n_heldout)
