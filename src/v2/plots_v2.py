"""v2 figures (all read results/v2 CSV/parquet outputs; nothing is recomputed here).

Usage: python -m src.v2.plots_v2 [--budget 30] [--group heldout]
Writes results/v2/plots/N<budget>_<group>/*.png. Default: every budget x {heldout, train}.

Encoding: colour = model family (fixed order, validated palette; baselines in neutral greys);
texture (hatch) / dashed line = forcing-only variant, solid = with past streamflow.
Every variant is labelled on an axis, so identity never depends on colour alone.
Fixes vs v1: PBIAS-HF scored by |PBIAS| in radar/heatmap (AUDIT N7); hydrograph aligned by date (N5).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.v2.config_v2 import RESULTS_V2

OUT = Path(RESULTS_V2)
FAMILY_COLOR = {"rf": "#257de0", "xgb": "#f47230", "gru": "#00b894", "lstm": "#f2a600", "me_lstm": "#ee7fac",
                "persistence": "#666666", "climatology": "#a8a8a8"}
FAMILY_NAME = {"rf": "RF", "xgb": "XGBoost", "gru": "GRU", "lstm": "LSTM", "me_lstm": "ME-LSTM"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ORDER = ["persistence", "climatology", "rf_forcing", "xgb_forcing", "gru_forcing", "lstm_forcing",
         "me_lstm_forcing", "rf_ar", "xgb_ar", "gru_ar", "lstm_ar", "me_lstm_ar"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "hatch.linewidth": 0.8})


def family(v):
    return v if v in ("persistence", "climatology") else v.rsplit("_", 1)[0]


def label(v):
    if v in ("persistence", "climatology"):
        return v.capitalize()
    f, kind = v.rsplit("_", 1)
    return f"{FAMILY_NAME[f]} ({'forcing only' if kind == 'forcing' else '+ past Q'})"


def style(v):
    c = FAMILY_COLOR[family(v)]
    forcing = v.endswith("_forcing")
    return dict(color="white" if forcing else c, edgecolor=c, hatch="////" if forcing else None, linewidth=1.2)


def _grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _present(df):
    return [v for v in ORDER if v in set(df.variant)]


def skill_bars(s, d):
    vs = _present(s)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.38 * len(vs) + 1.2), sharey=True)
    for ax, m, title in [(axes[0], "NSE_median", "Median NSE"), (axes[1], "KGE_median", "Median KGE (2009)")]:
        for i, v in enumerate(vs):
            r = s[s.variant == v].iloc[0]
            ax.barh(i, r[m], height=0.62, **style(v))
            lo, hi = r.get(m + "_min_seed", np.nan), r.get(m + "_max_seed", np.nan)
            if pd.notna(lo) and r["n_seeds"] > 1:
                ax.plot([lo, hi], [i, i], color=INK, lw=1.2)
            ax.text(r[m] + 0.01 if r[m] >= 0 else 0.01, i, f"{r[m]:.3f}", va="center", fontsize=8, color=INK)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[0].set_yticks(range(len(vs)), [label(v) for v in vs])
    axes[0].invert_yaxis()
    fig.text(0.01, -0.02, "Black line: range of the per-seed medians (DL, 3 seeds). Hatched = forcing only.",
             color=INK2, fontsize=8)
    _save(fig, d / "skill_bars.png")


def nse_distribution(per, s, d, budget):
    p = per[((per.budget == budget) | (per.budget == 0)) & per.seed.isin([0, 42])]
    vs = _present(s)
    data = [p[p.variant == v]["NSE"].dropna().clip(-1, 1).values for v in vs]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(vs) + 1.2))
    bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for patch, v in zip(bp["boxes"], vs):
        st = style(v)
        patch.set(facecolor=st["color"], edgecolor=st["edgecolor"], hatch=st["hatch"], linewidth=1.2)
    ax.set_yticks(range(1, len(vs) + 1), [label(v) for v in vs])
    ax.invert_yaxis()
    ax.set_xlabel("Per-basin NSE (clipped to [-1, 1]; whiskers 1.5 IQR, outliers hidden)")
    ax.set_title("Per-basin NSE distribution (DL: seed 42)", loc="left")
    _grid(ax)
    _save(fig, d / "nse_distribution.png")


def flood_metrics(s, d):
    vs = _present(s)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.38 * len(vs) + 1.2), sharey=True)
    for ax, m, title in [(axes[0], "MPTE_median", "Median peak-timing error (days, lower is better)"),
                         (axes[1], "PBIAS_HF_median", "Median high-flow bias, top 2 % (%, 0 is best)")]:
        for i, v in enumerate(vs):
            val = s[s.variant == v].iloc[0][m]
            ax.barh(i, val, height=0.62, **style(v))
            ax.text(val, i, f" {val:.2f}" if val >= 0 else f"{val:.1f} ", va="center",
                    ha="left" if val >= 0 else "right", fontsize=8, color=INK)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[0].set_yticks(range(len(vs)), [label(v) for v in vs])
    axes[0].invert_yaxis()
    fig.text(0.01, -0.02, "Negative PBIAS-HF = underestimation of high flows.", color=INK2, fontsize=8)
    _save(fig, d / "flood_metrics.png")


def compute_efficiency(s, eff, d):
    if eff is None or eff.empty:
        return
    vs = [v for v in ORDER if v in set(eff.variant)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.38 * len(vs) + 1.4))
    ax = axes[0]
    for i, v in enumerate(vs):
        val = eff[eff.variant == v].iloc[0]["latency_cpu_single_ms"]
        ax.barh(i, val, height=0.62, **style(v))
        ax.text(val, i, f" {val:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(range(len(vs)), [label(v) for v in vs])
    ax.invert_yaxis()
    ax.set_xlabel("ms per basin-day, 1 CPU thread (median of 100, log scale)")
    ax.set_title("Inference latency", loc="left")
    _grid(ax)
    ax = axes[1]
    for v in vs:
        e = eff[eff.variant == v].iloc[0]
        r = s[s.variant == v]
        if r.empty:
            continue
        st = style(v)
        ax.scatter(e["model_file_MB"], r.iloc[0]["NSE_median"], s=60, facecolor=st["color"],
                   edgecolor=st["edgecolor"], hatch=st["hatch"], linewidth=1.4, zorder=3)
        ax.annotate(label(v), (e["model_file_MB"], r.iloc[0]["NSE_median"]), xytext=(5, 3),
                    textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Serialized model size on disk (MB, log scale)")
    ax.set_ylabel("Median NSE")
    ax.set_title("Model size vs. skill", loc="left")
    _grid(ax, "both")
    _save(fig, d / "compute_efficiency.png")


def _normalised(s, eff):
    m = s[~s.variant.isin(["persistence", "climatology"])].set_index("variant")
    if eff is None or eff.empty:
        return None
    e = eff.set_index("variant")
    t = pd.DataFrame({"NSE": m["NSE_median"], "KGE": m["KGE_median"], "MPTE": m["MPTE_median"],
                      "|PBIAS-HF|": m["PBIAS_HF_median"].abs(),
                      "Latency": e["latency_cpu_single_ms"].reindex(m.index),
                      "Model size": e["model_file_MB"].reindex(m.index)}).dropna()
    n = t.copy()
    for c in t:
        rng = t[c].max() - t[c].min()
        x = (t[c] - t[c].min()) / (rng if rng > 0 else 1)
        n[c] = x if c in ("NSE", "KGE") else 1 - x          # higher = better on every axis
    return t, n


def radar_and_heatmap(s, eff, d):
    res = _normalised(s, eff)
    if res is None:
        return
    raw, n = res
    vs = [v for v in ORDER if v in n.index]
    cols = list(n.columns)
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist() + [0]
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    for v in vs:
        vals = n.loc[v, cols].tolist() + [n.loc[v, cols[0]]]
        ax.plot(ang, vals, color=FAMILY_COLOR[family(v)], lw=2, ls="--" if v.endswith("_forcing") else "-",
                label=label(v))
    ax.set_xticks(ang[:-1], cols)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.5", "0.75", "1"], color=INK2, fontsize=7)
    ax.set_rlabel_position(360 / len(cols) / 2)   # ring labels between the first two axes
    ax.set_title("Min-max scaled across models; 1 = best on every axis", fontsize=9, color=INK2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=8)
    _save(fig, d / "radar_all_models.png")

    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(vs) + 1.2))
    im = ax.imshow(n.loc[vs, cols].values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, v in enumerate(vs):
        for j, c in enumerate(cols):
            x = n.loc[v, c]
            ax.text(j, i, f"{raw.loc[v, c]:.3g}", ha="center", va="center", fontsize=7.5,
                    color="white" if x > 0.6 else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(vs)), [label(v) for v in vs])
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, label="scaled score (1 = best)", fraction=0.03)
    ax.set_title("Cell text = raw value; shade = scaled score", loc="left", fontsize=9, color=INK2)
    _save(fig, d / "score_heatmap.png")


def convergence(budget, d):
    hd = OUT / "dl_history"
    fams = ["gru", "lstm", "me_lstm"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    any_ = False
    for ax, f in zip(axes, fams):
        for kind, ls in [("forcing", "--"), ("ar", "-")]:
            for p in sorted(hd.glob(f"{f}_{kind}_N{budget}_s*.csv")):
                h = pd.read_csv(p)
                ax.plot(h.epoch, h.val_nse_median, color=FAMILY_COLOR[f], ls=ls, lw=1.5, alpha=0.85)
                any_ = True
        ax.set_title(FAMILY_NAME[f], loc="left")
        ax.set_xlabel("Epoch")
        _grid(ax, "both")
    axes[0].set_ylabel("Validation median per-basin NSE")
    axes[0].plot([], [], color=INK2, ls="-", label="+ past Q")
    axes[0].plot([], [], color=INK2, ls="--", label="forcing only")
    axes[0].legend(loc="lower right", fontsize=8)
    if any_:
        _save(fig, d / "convergence_curves.png")
    else:
        plt.close(fig)


def hydrograph(budget, d):
    p = OUT / "hydrograph_data.parquet"
    if not p.exists():
        return
    h = pd.read_parquet(p)
    show = ["persistence|N0|s0", f"xgb_ar|N{budget}|s42", f"xgb_forcing|N{budget}|s42",
            f"lstm_ar|N{budget}|s42", f"lstm_forcing|N{budget}|s42"]
    basins = list(dict.fromkeys(h.basin))
    fig, axes = plt.subplots(len(basins), 1, figsize=(12, 3.0 * len(basins)))
    for ax, b in zip(np.atleast_1d(axes), basins):
        g = h[h.basin == b].set_index("date")
        g = g.loc[g.index >= g.index.max() - pd.Timedelta(days=365)]    # last year, readable
        ax.plot(g.index, g.obs, color=INK, lw=1.6, label="Observed")
        for c in show:
            if c in g:
                v = c.split("|")[0]
                ax.plot(g.index, g[c], color=FAMILY_COLOR[family(v)], lw=1.1,
                        ls="--" if v.endswith("_forcing") else "-", label=label(v))
        ax.set_title(f"Basin {b}", loc="left")
        ax.set_ylabel("Streamflow (mm/day)")
        _grid(ax, "y")
    np.atleast_1d(axes)[0].legend(ncol=3, fontsize=8, loc="upper right")
    fig.text(0.01, -0.01, "Held-out basins at the 10th/50th/90th percentile of persistence NSE; last 365 days "
             "of the common evaluation set; DL seed 42.", color=INK2, fontsize=8)
    _save(fig, d / "hydrograph_comparison.png")


def nse_vs_persistence(per, budget, d, basins_subset):
    p = per[((per.budget == budget) | (per.budget == 0)) & per.seed.isin([0, 42])]
    p = p[p.basin.isin(basins_subset)]
    pers = p[p.variant == "persistence"].set_index("basin")["NSE"]
    vs = [v for v in ORDER[1:] if v in set(p.variant)]
    ncol = 4
    nrow = int(np.ceil(len(vs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.0 * nrow), sharex=True, sharey=True)
    for ax, v in zip(axes.flat, vs):
        m = p[p.variant == v].set_index("basin")["NSE"]
        x, y = pers.reindex(m.index).clip(-1, 1), m.clip(-1, 1)
        ax.scatter(x, y, s=3, color=FAMILY_COLOR[family(v)], alpha=0.35, linewidths=0)
        ax.plot([-1, 1], [-1, 1], color=INK2, lw=0.8)
        share = float((m > pers.reindex(m.index)).mean())
        ax.set_title(f"{label(v)}\nabove persistence: {share:.0%}", loc="left", fontsize=8.5)
        _grid(ax, "both")
    for ax in list(axes.flat)[len(vs):]:
        ax.set_visible(False)
    fig.supxlabel("Persistence NSE (clipped to [-1, 1])", color=INK2, fontsize=9)
    fig.supylabel("Model NSE", color=INK2, fontsize=9)
    _save(fig, d / "nse_vs_persistence.png")


def run(budget=None, group=None):
    per = pd.read_csv(OUT / "per_basin_metrics.csv")
    summ = pd.read_csv(OUT / "summary.csv")
    eff = pd.read_csv(OUT / "efficiency.csv") if (OUT / "efficiency.csv").exists() else None
    budgets = [budget] if budget else sorted(summ.budget.unique())
    groups = [group] if group else ["heldout", "train"]
    for b in budgets:
        tb = set((OUT / f"train_basins_N{b}.txt").read_text().split())
        for g in groups:
            d = OUT / "plots" / f"N{b}_{g}"
            s = summ[(summ.budget == b) & (summ.group == g)]
            if s.empty:
                continue
            e = eff[(eff.budget == b)] if eff is not None else None
            subset = tb if g == "train" else set(per.basin) - tb
            skill_bars(s, d)
            nse_distribution(per[per.basin.isin(subset)], s, d, b)
            flood_metrics(s, d)
            compute_efficiency(s, e, d)
            radar_and_heatmap(s, e, d)
            nse_vs_persistence(per, b, d, subset)
            convergence(b, d)
            hydrograph(b, d)
            print(f"plots -> {d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--group", default=None)
    a = ap.parse_args()
    run(a.budget, a.group)
