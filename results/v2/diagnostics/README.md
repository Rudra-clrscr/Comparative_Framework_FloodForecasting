# DL diagnostics: why the three v1 DL models tied, and the val/test gap

Produced by `scripts/diagnose_dl.py` (run by `run_v2.py`, step `diagnose`). Files in this folder:
`{tag}_summary.csv` (per model and basin group), `{tag}_per_basin.csv`, `{tag}_pairs.csv` (agreement between
models), `{tag}_meta.json`. Tags: `v1` = the frozen v1 GRU/LSTM/ME-LSTM checkpoints on the v1 processed data,
using v1's row-based windows; `v2_N30_s42` = the v2 seed-42 DL runs on the v2 common evaluation set.
Groups: the 30 training basins and a seed-42 random sample of 500 held-out basins. NSE is computed per basin in
normalised units. Per-basin NSE does not change under a per-basin affine rescaling, so these values equal mm/day
NSE on the same days.

Each question below gets a verdict from the columns of `v1_summary.csv` / `v1_pairs.csv` / `v1_meta.json`.

## 1. Is the tie a bug in the validation or test computation? **No.**
- The pooled validation NSE recomputed from the saved checkpoints matches the v1 training history to 4 decimals:
  GRU 0.5547 vs 0.5547, LSTM 0.5605 vs 0.5605, ME-LSTM 0.5617 vs 0.5617 (`v1_meta.json`).
- On the training basins, the median test NSE (0.573–0.588) is close to the median validation NSE computed with
  the same function on the same basins (0.573–0.580) (`nse_test_median`,
  `nse_val_median_same_function_same_basins`).

## 2. Did the models collapse (constant output, or climatology)? **No.**
- If precipitation is permuted across time, median NSE drops by 0.458–0.480 on the training basins and by
  0.347–0.355 on held-out basins (`nse_drop_precip_permuted_median`). The models use the forcing.
- The median ratio of prediction std to observed std is 0.697–0.776 (`pred_std_ratio_median`): the output is
  smoothed but not flat. Only 2.8–6.7% of basins have prediction variance below 10% of the observed variance
  (`frac_basins_pred_var_below_10pct`).
- Every model beats day-of-year climatology by a wide margin (`skill_vs_clim_median` 0.27–0.52).

## 3. Then why are they indistinguishable? **Convergence to the same function.**
- The three architectures received the same 7 forcings, the same 30 basins, the same loss and the same
  training schedule. Their predictions correlate with median r = 0.944–0.980 (`median_corr_of_predictions`,
  v1_pairs.csv). Per-basin NSE differs by a median of only 0.013–0.052 (`median_abs_nse_diff`).
- The v2 DL runs show the same pattern. Within each input set, the per-seed held-out medians of GRU, LSTM and
  ME-LSTM overlap. With past streamflow, the seed range of one LSTM (0.721–0.779) is wider than the gap between
  the best and worst DL architecture (`results/v2/dl_seeds.csv`). The gates of an LSTM, a GRU, or an LSTM with a
  small static-feature embedding do not change what 30 basins of daily forcing can teach.

## 4. The validation/test gap is spatial, not temporal
- The v1 headline validation NSE (≈0.55–0.56) came from the 30 training basins. The headline test NSE (≈0.35)
  came from basins the models never saw.
- On the training basins, test NSE (0.573–0.588) ≈ validation NSE: no temporal overfitting.
- On held-out basins, test NSE is 0.344–0.356 (v1) and 0.322–0.371 (v2 forcing-only). The drop is the cost of
  generalising from 30 basins to new catchments.
- Adding past streamflow largely removes the gap. In `v2_N30_s42_summary.csv` the `_ar` models score 0.776–0.807
  on training basins and 0.696–0.748 on held-out basins. The observed Q(t-1) carries the basin-specific information
  that forcing-only models must otherwise infer.

## Conclusion
Not a bug and not a collapse. The three v1 DL models tie because, with identical inputs and a small training set,
they converge to nearly the same rainfall–runoff mapping. The large v1 gap between the tree models (NSE ≈ 0.77–0.80)
and the DL models (≈ 0.35) came from an **input asymmetry**, not from the architectures. Only the tree models had
lagged streamflow, and that input was contaminated by forward interpolation (AUDIT.md N3). With identical inputs in
v2, the families are close (see `results/v2/FINDINGS.md`).
