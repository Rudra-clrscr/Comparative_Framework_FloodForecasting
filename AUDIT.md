# AUDIT.md — Phase 1 audit of the v1 pipeline

Date: 2026-12-02. Scope: every file under `src/`, `configs/`, `run_pipeline.{py,sh}`,
`requirements.txt`, the v1 outputs in `results/metrics/` (CSV/TXT/JSON only), and the
processed data in `data/processed/` + `data/metadata/` (parquet/txt only).
**No pickle or `.pt` file was loaded.** No code behaviour was changed.

Evidence produced for this audit: `scripts/audit_scan.py` → `results/v2/audit/`
(`v1_basin_scan.csv`, `v1_train_basins_reconstructed.json`, `audit_scan_stdout.txt`),
and `tests/` (see the last section).

## 1. Pipeline in 15 lines

1. `extract.py` untars `Caravan-csv.tar.xz` (23.4 GB, at `F:\METHOD2\`) into `data/raw/`. **`data/raw/` is currently absent**; processed data exists.
2. `preprocess.py` per basin: drop if >5 % streamflow NaN in 1980-10-01…2014-09-30; gap-fill (`gap_fill`); drop rows with NaN target; split by date (train 1980–2000, val 2000–2005, test 2005–2014).
3. Per-basin z-score of the 7 `DYNAMIC_FEATURES` and the target with train-period stats → `basin_stats.pkl`. Static: 9 attributes, global z-score over all basins, NaN→0.
4. Writes `<id>.parquet` (all 38 ERA5 columns + streamflow) and `<id>_tabular.parquet` (lags/rolls/static) for each split. 4,841 basins kept (`basin_list.txt`).
5. `train_rf.py`: RF on train tabular rows of 50 sampled basins. `train_xgb.py`: XGB on 200 sampled basins, early stopping on their val rows.
6. `train_dl.py`: GRU/LSTM/ME-LSTM on 30 sampled basins, 365-day windows of the 7 forcings + static, MSE loss on normalised flow, AMP, cosine LR, checkpoint on val NSE.
7. `evaluate.py`: scores each model on the test split of all 4,841 basins, per-basin NSE/KGE/MPTE/PBIAS-HF in mm/day, median + IQR → `summary.csv`; latency/memory/training time.
8. `visualize/*`: 8 figures from `summary.csv`, `nse_per_basin.pkl`, `*_history.csv`, `hydrograph_data.pkl`.

## 2. Pre-registered findings A1–A9

| # | Status | Evidence (file:line) | Notes / extension |
|---|---|---|---|
| A1 Input asymmetry | **Confirmed, larger than stated** | `preprocess.py:154-171`, `train_rf.py:36-37` (X = every column except target), `dataset.py:28-29,39-40` | Trees get **137 features**: 6 streamflow lags, 7×6 forcing lags, 7×3×2 rolling stats, 9 static, **and all 38 same-day ERA5 columns** in the parquet (31 not in `DYNAMIC_FEATURES`, not normalised (`preprocess.py:142-147`), incl. 12 soil-moisture columns). DL gets the 7 forcings for days **t-365…t-1 only** (no same-day forcing, no past flow). The asymmetry is in variables, timing and autoregression. |
| A2 No baseline | **Confirmed** | `grep -ri "persist\|climatolog\|baseline" src` → nothing | |
| A3 Unequal training sets | **Confirmed + extended** | `train_rf.py:19,26-28`, `train_xgb.py:18,25-27`, `train_dl.py:38,49-53`, `configs/*.yaml` | Different samplers → nearly disjoint sets: RF∩XGB = 2, RF∩DL = 0, XGB∩DL = 1 basins; union = 277 (reconstructed, see caveat in `scripts/audit_scan.py`). RF uses no validation data; XGB early-stops on val of its 200 basins; DL checkpoints on val of its 30. Effective tree counts differ from the configs; see **N1**. |
| A4 Identical DL test scores | **Observed; cause not yet determined** | `summary.csv` | Medians agree to 4×10⁻⁴ (NSE) / 1×10⁻³ (KGE), but IQRs (0.357/0.349/0.373) and MPTE (7.41/6.68/8.16 d) differ, so predictions are **not** identical. Candidate explanations to test in Phase 2 (§4.5): 4,811 of 4,841 test basins (99.4 %) were never seen by the DL models, so the median measures generalisation from 30 basins; ME-LSTM is architecturally almost an LSTM (**N6**); same data, seed and order. |
| A5 Val ≫ test | **Confirmed that the two numbers are not comparable** | `train_dl.py:106-119` vs `evaluate.py:277-282,306` | Val NSE = **one pooled NSE over the concatenated, normalised series of the 30 training basins**. Test NSE = **median of per-basin NSE** (mm/day) over 4,841 mostly unseen basins. Metric, basin set and period all differ. `PROJECT_CONTEXT.md §7` says val NSE is computed on de-normalised predictions; it is not. |
| A6 Temporal split only | **Confirmed** | `evaluate.py:155` (all of `basin_list`), `config.py:17-22` | Held out by construction (never used in training or validation): RF 4,791, XGB 4,641, DL 4,811; held out from **all** models: 4,564. |
| A7 Different evaluation windows | **Confirmed, quantified** | `evaluate.py:107,269` (DL rows `[365:]`), `evaluate.py:178` (ML `dropna()`) | Every basin: tree models are scored on **exactly 335 more days** (first ML day 2005-10-31 vs DL 2006-10-01 in most basins). Totals: ML 15,685,980 vs DL 14,064,245 basin-days. PBIAS-HF's 98th-percentile threshold is computed per window, so even the threshold differs between families. |
| A8 Text/code mismatch | **Confirmed + extended** | `config.py:24`; `summary.csv` | Lags are {1,2,3,7,14,30}. XGB latency = 5.115 ms. Latency protocols are **not comparable**: RF/XGB time `predict` on a 100-row batch, 20 repeats (`evaluate.py:195,239`); DL times one 365-step sequence, batch 1, 50 repeats, on GPU when available (`evaluate.py:285-298`); XGB predicts with `device="cuda"` from host numpy (`xgboost_model.py:22`). Figure axis says "median, 100 runs" (`plot_compute.py:20`). Memory: pickle size (RF/XGB) vs parameter bytes (DL) (`metrics.py:86-103`). Training time: RF/XGB exclude data loading; DL includes per-epoch validation. |
| A9 Loose metric definitions | **Confirmed** | `metrics.py:23-69` | **KGE:** coded as Gupta et al. 2009 (α = σ_sim/σ_obs). `context.md` asks for "2009 form with γ = CV ratio", but the CV-ratio form is KGE′ (Kling et al. 2012). Decision needed (§5). **PBIAS-HF:** threshold = 98th percentile of observed flow **within that basin's evaluated test window**; `100·Σ(sim−obs)/Σobs`; negative = underestimation. **MPTE:** `find_peaks` with prominence 0.5·σ_obs (applied to both series), min distance 5 d; each observed peak matched to the nearest simulated peak with **no maximum window**; mean per basin, median across basins; NaN if no peaks. NaN counts are never reported (`evaluate.py:193` silently drops NaN NSE). |

## 3. New findings

| # | Finding | Evidence | Impact |
|---|---|---|---|
| **N1** | **YAML BOM bug: the first key of every config is ignored.** All 5 `configs/*.yaml` start with `EF BB BF`; `train_*.py` open them with the locale codec (cp1252), so the first key becomes `'ï»¿n_estimators'` etc. | `configs/rf.yaml` bytes; `train_rf.py:47-49,60`, `train_xgb.py:46-48,66`; `*_arch.json` keys; xfail tests in `test_leakage.py` | **RF ran with 500 trees (code default), not 100**, which fits the 269 MB / 925 s / 103 ms cost figures. **XGB ran with a 1,000-round cap, not 500** (actual best iteration is only in `xgb_model.pkl`, not loaded). DL: `hidden_size`/`static_embed_dim` defaults equal the YAML values, so no effect. `PROJECT_CONTEXT.md §6` (and probably the manuscript) states 100/500. |
| **N2** | Same-day forcing goes to trees only; 31 un-normalised extra ERA5 columns go to trees only. | see A1 | Must be resolved by the variant design (§5 decision 4). |
| **N3** | **Gap filling uses future observations and fills more than documented.** `interpolate(method="time", limit=3)` (a) uses the value after the gap, so a filled Q_{t-1} contains Q_t and leaks into `streamflow_lag1` at day t; (b) fills the first 3 days of longer gaps; (c) interpolated values are later scored as observed targets. Loop at lines 80-83 is a no-op. | `preprocess.py:73-85,103`; `test_gap_filled_lags_invariant_to_future_streamflow` (lag1 moves 99 → 5099 when Q_t is perturbed); `test_gap_fill_leaves_long_gaps_untouched` | Prevalence **unknown**: needs the raw data (`data/raw/` absent). |
| **N4** | **Lags/rolls are row-based across dropped days.** Rows with unfilled NaN target are dropped (`preprocess.py:108`) before `shift`/`rolling` (`:159-163`); DL windows (`dataset.py:39`) also span gaps. | scan: date gaps in train 712 basins (1,973 gaps), val 254 (479), test 539 (1,194); `test_lags_are_date_based_across_dropped_rows` | "lag 1" can be many days old; 365-step DL windows can span >365 days. |
| **N5** | **Hydrograph figure misaligned.** ML predictions taken from tabular rows `[365:]`, but the tabular frame already starts 30 days later → tree curves plotted **30 days late** (more for gappy basins). X-axis is a row counter because `date` is the index, not a column. Basins are first/middle/last in the list, not "representative". | `evaluate.py:331-339,371-395` | v1 `hydrograph_comparison.png` should not be reused. |
| **N6** | **"ME-LSTM" is neither EA-LSTM nor mass-conserving.** It is a standard 2-layer LSTM with `Linear(9→32)+ReLU` static embedding concatenated at every step. EA-LSTM (Kratzert et al. 2019) feeds static inputs only to the input gate; MC-LSTM (Hoedt et al. 2021) enforces mass conservation. | `me_lstm.py:20-50` | Manuscript §3.4.5 description and citation must match the code. An `_ar` channel is technically trivial (no conservation constraint to break). |
| **N7** | **Radar & heatmap invert PBIAS-HF.** Signed PBIAS is min-max scaled as "lower = better", so −50 % (DL) scores 1.0 and −21 % (XGB) scores 0.0. Should use \|PBIAS\|. | `plot_radar.py:16-18`; `plot_heatmap.py:11` reuses it | v1 `radar_all_models.png`, `score_heatmap.png` wrong on that axis. |
| **N8** | Basin count: `basin_list.txt` has **4,841** basins, all scorable by every model; paper/PROJECT_CONTEXT say 4,840. | scan | **Explained (Phase 2):** `basin_list.txt` has no trailing newline, so `wc -l` reports 4,840 lines for 4,841 entries; the "4,840" in the paper is a line-count artefact. v2 preprocessing from raw keeps the identical 4,841 basins. |
| **N9** | Normalisation scope: target and 7 forcings per basin, train-period stats → no temporal leakage. Static: global z-score over all 4,841 basins incl. held-out ones (attributes only, no target information). Same static vector for all DL runs. | `preprocess.py:127-147`, `attributes.py:76-83` | Acceptable; state it. |
| **N10** | Reproducibility: single seed; `cudnn.deterministic=False` (`seed.py:11`); AMP; unpinned `requirements.txt`; **`venv313` is broken** (its base Python 3.13 Store install no longer exists). System Python 3.12.10 has numpy 2.5.4, pandas 3.1.1, sklearn 1.9.1, xgboost 3.4.1, **no torch**. | `venv313/pyvenv.cfg` | v1 environment cannot be reproduced as-is. |
| **N11** | No MultiMet code path: only the standard Caravan CSV columns are used. | `grep -i multimet` → nothing | Data statement should not mention MultiMet unless used. |
| **N12** | ML evaluation relies on positional column order (`.values`) taken from the first basin. Checked: 0 column-order mismatches across 4,841 test tabular files. | `evaluate.py:179-181`; scan | No v1 impact; fragile. |

Hardware (for the efficiency protocol): AMD Ryzen 7 7445HS, 31.3 GB RAM, NVIDIA RTX 4050 Laptop 6 GB. Disk free: F: 775 GB.

## 4. v1 frozen

`results/metrics/` and `results/plots/` copied to `results/v1/{metrics,plots}/` (28 files, 272 MB),
SHA-256 verified identical (`results/v1/SHA256SUMS.txt`), files set read-only.
`.gitignore` extended so `results/v1/**/*.pkl|*.pt` are never committed.

## 5. Decisions needed before Phase 2

1. **Environment.** Create `.venv` (Python 3.12) with pinned versions + CUDA torch (≈2.5 GB download)? Needed for DL tests, diagnostics and training.
2. **Unpickling.** v2 needs per-basin target stats to compute KGE/PBIAS in mm/day (NSE is affine-invariant, the others are not). Options: (a) load `data/metadata/basin_stats.pkl` (created by your v1 run); (b) recompute from raw (needs 3). v1 diagnostics (§4.5) also need `*_best.pt` (`torch.load(weights_only=True)`, safe) and optionally `xgb_model.pkl` for its best iteration.
3. **Re-preprocessing from raw.** Fixing N3/N4 and building the `_ar`/`_forcing` variants requires extracting the 23.4 GB archive and re-running preprocessing: well over 30 min. Proceed?
4. **"Weather" in the like-for-like variants.** Recommendation: every model family gets the **same 7 forcings for days ≤ t** + 9 static (+ streamflow ≤ t-1 in `_ar`); trees keep their lag/rolling engineering of those 7 only. Alternative: give DL all 38 ERA5 columns.
5. **KGE form.** Keep the coded 2009 form (α = σ ratio, cite Gupta et al. 2009), or switch to KGE′ (γ = CV ratio, Kling et al. 2012)?
6. **Tree hyperparameters after the BOM fix.** Use the config values the paper states (RF 100 trees, XGB ≤500 rounds), or the values v1 actually ran (500 / ≤1000)? Recommendation: config values, with the v1 discrepancy recorded in the changelog.

## 6. Test results (`python -m pytest tests -q -rxXs`)

```
22 passed, 1 skipped, 10 xfailed
```
- **Passed:** metric sanity (NSE = 1 perfect / 0 mean predictor / NaN constant obs / affine invariance; KGE = 1 perfect and component checks; PBIAS-HF hand-built −20 % and sign; MPTE 0 and 2-day lag), leakage on contiguous series (lags use only ≤ t-1, lag k = day t-k exactly, forcing ≤ t, target not a feature, features invariant to future Q), gap-fill of ≤3-day gaps, v1 window sizes.
- **xfail (strict) = confirmed v1 defects:** alignment ×2 (A7), gap-fill leakage (N3), long-gap filling (N3), row-based lags (N4), config first key ×5 (N1). Strict means each becomes a failure once fixed, so its marker must be removed in Phase 2.
- **Skipped:** DL window leakage test (`BasinDataset`) needs torch.
