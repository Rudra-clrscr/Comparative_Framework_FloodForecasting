"""v2 preprocessing: raw Caravan CSV -> one continuous daily parquet per basin.

Differences from v1 (see AUDIT.md N3/N4):
  * continuous daily index DATA_START..TEST_END (no dropped rows, so every lag is a
    calendar-day lag and every DL window spans exactly SEQ_LEN days);
  * observed streamflow is never interpolated: missing targets stay NaN and are
    neither trained on nor scored;
  * gaps are filled causally only (forward fill, <= N days), never with later values:
      - forcing:            ffill(limit=3) on the 7 forcing columns
      - streamflow input:   q_in[t] = last observed Q among days t-1 .. t-1-3, else NaN
                            q_in_missing[t] = 1 if Q_{t-1} itself was not observed
  * normalisation stats (per basin, training period, observed values only) are saved
    as parquet, not pickle.

Usage:  python -m src.v2.preprocess_v2 [--workers 8] [--limit N]
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.attributes import get_static_features, load_all_attributes, normalize_static
from src.data.preprocess import discover_basin_files, load_basin
from src.v2.config_v2 import (
    DATA_END, DATA_RAW, DATA_START, DATA_V2, MAX_NAN_FRACTION, META_V2, PERIODS, TARGET_COL,
    forcing_cols, v2_settings,
)

TRAIN_START, TRAIN_END = PERIODS["train"]
TEST_START, TEST_END = PERIODS["test"]


def build_basin_frame(raw: pd.DataFrame, fcols, f_ffill: int, q_ffill: int):
    """Return (frame, stats, reason). frame is None when the basin fails QC."""
    missing = [c for c in fcols + [TARGET_COL] if c not in raw.columns]
    if missing:
        return None, None, f"missing columns {missing}"
    idx = pd.date_range(DATA_START, DATA_END, freq="D", name="date")
    df = raw[~raw.index.duplicated()].reindex(idx)

    q = df[TARGET_COL].astype(float)
    q = q.where(q >= 0)  # negative discharge is not physical; treat as missing
    study = q.loc[TRAIN_START:TEST_END]
    if study.isna().mean() > MAX_NAN_FRACTION:
        return None, None, f"streamflow NaN fraction {study.isna().mean():.3f} > {MAX_NAN_FRACTION}"
    if q.loc[TRAIN_START:TRAIN_END].notna().sum() < 365:
        return None, None, "fewer than 365 observed training days"
    if q.loc[TEST_START:TEST_END].notna().sum() < 30:
        return None, None, "fewer than 30 observed test days"

    forcing = df[fcols].astype(float).ffill(limit=f_ffill)
    f_train = forcing.loc[TRAIN_START:TRAIN_END]
    f_mean, f_std = f_train.mean(), f_train.std().replace(0, 1.0).fillna(1.0)
    q_train = q.loc[TRAIN_START:TRAIN_END].dropna()
    q_mean = float(q_train.mean())
    q_std = float(q_train.std()) or 1.0

    q_prev = q.shift(1)                               # Q_{t-1}
    q_in = q_prev.ffill(limit=q_ffill)                # last observed Q at or before t-1 (<= q_ffill days carried)
    out = pd.DataFrame(index=idx)
    for c in fcols:
        out[c] = ((forcing[c] - f_mean[c]) / f_std[c]).astype(np.float32)
    out["q_obs"] = q.astype(np.float32)
    out["q_norm"] = ((q - q_mean) / q_std).astype(np.float32)
    out["q_in"] = q_in.astype(np.float32)
    out["q_in_norm"] = ((q_in - q_mean) / q_std).astype(np.float32)
    out["q_in_missing"] = q_prev.isna().astype(np.float32)

    stats = {"q_mean": q_mean, "q_std": q_std}
    stats.update({f"mean_{c}": float(f_mean[c]) for c in fcols})
    stats.update({f"std_{c}": float(f_std[c]) for c in fcols})
    return out, stats, "ok"


def _process(args):
    basin_id, path, out_dir, fcols, f_ffill, q_ffill = args
    raw = load_basin(Path(path))
    if raw is None:
        return basin_id, None, "unreadable"
    frame, stats, reason = build_basin_frame(raw, fcols, f_ffill, q_ffill)
    if frame is None:
        return basin_id, None, reason
    frame.to_parquet(Path(out_dir) / f"{basin_id}.parquet")
    return basin_id, stats, reason


def run(raw_dir=DATA_RAW, out_dir=DATA_V2, meta_dir=META_V2, workers=8, limit=None, basins=None):
    t0 = time.time()
    s = v2_settings()
    fcols = forcing_cols()
    f_ffill = int(s["gap_fill"]["forcing_ffill_days"])
    q_ffill = int(s["gap_fill"]["streamflow_input_ffill_days"])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(meta_dir).mkdir(parents=True, exist_ok=True)

    attr = load_all_attributes(raw_dir)
    static = get_static_features(attr)
    static_norm, static_stats = normalize_static(static)
    static_norm.to_parquet(Path(meta_dir) / "static_normalized.parquet")
    pd.DataFrame({"mean": static_stats["mean"], "std": static_stats["std"]}).to_csv(
        Path(meta_dir) / "static_stats.csv")

    files = discover_basin_files(raw_dir)
    items = sorted(files.items())
    if basins is not None:
        items = [(b, p) for b, p in items if b in set(basins)]
    if limit:
        items = items[:limit]
    jobs = [(b, str(p), out_dir, fcols, f_ffill, q_ffill) for b, p in items]

    results = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_process, jobs, chunksize=8)):
            results.append(r)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(jobs)} basins, {time.time() - t0:.0f}s", flush=True)

    qc = pd.DataFrame([(b, r) for b, _, r in results], columns=["basin", "status"]).sort_values("basin")
    qc.to_csv(Path(meta_dir) / "qc_log.csv", index=False)
    kept = sorted(b for b, st, _ in results if st is not None)
    stats = pd.DataFrame({b: st for b, st, _ in results if st is not None}).T.sort_index()
    stats.index.name = "basin"
    stats.to_parquet(Path(meta_dir) / "basin_stats.parquet")
    Path(meta_dir, "basin_list.txt").write_text("\n".join(kept))
    no_static = [b for b in kept if b not in static_norm.index]
    print(f"Kept {len(kept)} / {len(jobs)} basins ({len(no_static)} without static attributes) "
          f"in {time.time() - t0:.0f}s")
    return kept


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default=DATA_RAW)
    ap.add_argument("--out_dir", default=DATA_V2)
    ap.add_argument("--meta_dir", default=META_V2)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.raw_dir, a.out_dir, a.meta_dir, a.workers, a.limit)
