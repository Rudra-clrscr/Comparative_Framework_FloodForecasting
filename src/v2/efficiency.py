"""Efficiency measurement protocol (context.md 4.7).

Usage: python -m src.v2.efficiency [--budget 30] [--seed 42]

For each trained run of the given budget/seed, N_PROC (3) fresh subprocesses (all models x repeats
in a seeded shuffled order) each measure:
  * latency_cpu_single_ms : one basin-day prediction (tree: 1 feature row; DL: 1 window of 365 days)
  * latency_cpu_batch_ms  : one call predicting B=64 basin-days (64 rows/windows of one held-out
                            basin; same shapes as 64 different basins)
  * latency_gpu_single_ms / latency_gpu_batch_ms : DL only, CUDA, synchronised
  CPU runs are single-threaded for every model (torch.set_num_threads(1), RF n_jobs=1,
  XGB nthread=1) so the numbers reflect one edge-device core. Within a process each latency is the
  median of N_REPS (100) calls after N_WARMUP (5) discarded warm-up calls (p90 also saved).
  Reported value = median over the N_PROC processes, with min and max across processes.
  Each measuring process disables Windows power throttling (EcoQoS) and runs at high priority:
  the smoke run showed 3-10x differences between processes without this.
  * model_file_MB : size of the serialized model on disk (RF joblib, XGB .ubj, DL state_dict .pt)
  * runtime_init_MB : resident memory added by the FIRST load + call (library code paged in,
                      thread pools); measured once, then that model copy is discarded
  * model_load_MB   : resident memory added by loading the model again into the warmed process
                      (= memory attributable to the model itself)
  * peak_process_MB : process peak working set minus the post-import baseline, i.e. runtime init +
                      model + batch inference (Windows peak_wset / Unix ru_maxrss)
  The paper should report model_file_MB as "model size" and peak_process_MB as "inference memory",
  stating both definitions.
Training time comes from runs.csv (wall clock of fit/epoch loop; feature construction excluded).
Hardware is written to results/v2/hardware.json.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.v2.config_v2 import RESULTS_V2

B = 64
N_WARMUP = 5
N_REPS = 100
N_PROC = 3


def _no_throttling():
    """Disable Windows 11 power throttling (EcoQoS) and raise priority for this process."""
    try:
        import psutil
        p = psutil.Process()
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PPTS(ctypes.Structure):
                _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                            ("StateMask", wintypes.ULONG)]
            st = PPTS(1, 0x1, 0x0)   # PROCESS_POWER_THROTTLING_EXECUTION_SPEED, state off
            k = ctypes.windll.kernel32
            k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))
            p.nice(psutil.HIGH_PRIORITY_CLASS)
        else:
            p.nice(-5)
    except Exception:
        pass


def hardware() -> dict:
    import psutil
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": platform.processor(), "cpu_physical_cores": psutil.cpu_count(logical=False),
            "cpu_logical_cores": psutil.cpu_count(), "ram_GB": round(psutil.virtual_memory().total / 2**30, 1)}
    if sys.platform == "win32":
        try:
            info["cpu"] = subprocess.run(["powershell", "-NoProfile", "-Command",
                                          "(Get-CimInstance Win32_Processor).Name"],
                                         capture_output=True, text=True, timeout=30).stdout.strip() or info["cpu"]
        except Exception:
            pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["gpu"] = None
    return info


def _rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def _peak_mb():
    import psutil
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):
        return mi.peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _time(fn, sync=None):
    for _ in range(N_WARMUP):
        fn()
    ts = []
    for _ in range(N_REPS):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def measure_one(variant, family, ar, model_path, n_features, basin) -> dict:
    """Runs inside the child process."""
    _no_throttling()
    import torch
    import joblib  # noqa: F401  all libraries imported BEFORE the memory baseline rss0,
    import sklearn.ensemble  # noqa: F401  so load_rss_MB / peak_inference_MB measure the
    import xgboost  # noqa: F401  model and its inference, not library code
    torch.set_num_threads(1)
    from src.v2.features import (dl_dynamic, eval_mask, load_frame, load_static, static_vector,
                                 tabular_features)
    from src.v2.config_v2 import SEQ_LEN
    static_df = load_static()
    df = load_frame(basin)
    pos = np.flatnonzero(eval_mask(df, "test"))[:B]
    sv = static_vector(static_df, basin, 9)
    if family in ("rf", "xgb"):
        X = tabular_features(df, sv, ar, list(static_df.columns)).iloc[pos]
        feats = Path(model_path.rsplit(".", 1)[0] + ".features.txt").read_text().splitlines()
        X1, XB = X[feats].iloc[:1].to_numpy(), X[feats].to_numpy()
    else:
        x = np.nan_to_num(dl_dynamic(df, ar), nan=0.0)
        win = np.stack([x[p - SEQ_LEN + 1:p + 1] for p in pos]).astype(np.float32)
        X1, XB = win[:1], win
    import gc

    def load():
        if family == "rf":
            import joblib
            mm = joblib.load(model_path)
            mm.set_params(n_jobs=1)
        elif family == "xgb":
            from xgboost import XGBRegressor
            mm = XGBRegressor()
            mm.load_model(model_path)
            mm.set_params(device="cpu", n_jobs=1)
        else:
            from src.v2.train_dl_v2 import build_model
            mm = build_model(family, int(n_features))
            mm.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
            mm.eval()
        return mm

    def first_call(mm):
        if family in ("rf", "xgb"):
            mm.predict(X1)
        else:
            with torch.no_grad():
                mm(torch.from_numpy(X1), torch.from_numpy(sv)[None])

    out = {}
    # 1) warm the runtime: the first load + call pages in library code (XGBoost: ~110 MB on this
    #    machine) - reported separately as runtime_init_MB, not as model memory
    base = _rss_mb()
    m = load()
    first_call(m)
    out["runtime_init_MB"] = _rss_mb() - base
    del m
    gc.collect()
    # 2) model-attributable memory: load again into the warmed process
    rss0 = _rss_mb()
    m = load()
    out["model_load_MB"] = _rss_mb() - rss0
    if family in ("rf", "xgb"):
        out["latency_cpu_single_ms"], out["latency_cpu_single_p90_ms"] = _time(lambda: m.predict(X1))
        out["latency_cpu_batch_ms"], out["latency_cpu_batch_p90_ms"] = _time(lambda: m.predict(XB))
    else:
        s1 = torch.from_numpy(sv)[None]
        sB = s1.expand(len(XB), -1)
        x1, xB = torch.from_numpy(X1), torch.from_numpy(XB)
        with torch.no_grad():
            out["latency_cpu_single_ms"], out["latency_cpu_single_p90_ms"] = _time(lambda: m(x1, s1))
            out["latency_cpu_batch_ms"], out["latency_cpu_batch_p90_ms"] = _time(lambda: m(xB, sB))
            # CPU-side peak must be read before CUDA is initialised (the context adds host memory)
            out["peak_process_MB"] = _peak_mb() - base
            if torch.cuda.is_available():
                g = m.to("cuda")
                gx1, gs1, gxB, gsB = x1.cuda(), s1.cuda(), xB.cuda(), sB.cuda()
                sync = torch.cuda.synchronize
                out["latency_gpu_single_ms"], out["latency_gpu_single_p90_ms"] = _time(lambda: g(gx1, gs1), sync)
                out["latency_gpu_batch_ms"], out["latency_gpu_batch_p90_ms"] = _time(lambda: g(gxB, gsB), sync)
                m = g.to("cpu")
    # process peak above the post-import baseline: runtime init + model + CPU batch inference
    out.setdefault("peak_process_MB", _peak_mb() - base)
    out["batch_size"] = int(len(XB))
    out["n_warmup"], out["n_reps"], out["cpu_threads"] = N_WARMUP, N_REPS, 1
    return out


def main(budget: int, seed: int):
    from src.v2.runs import budget_basins, load_runs
    from src.v2.features import load_basin_list
    runs = load_runs()
    runs = runs[(runs.budget == budget) & (runs.seed == seed)]
    held = [b for b in load_basin_list() if b not in set(budget_basins(budget))]
    basin = held[0]
    hw = hardware()
    Path(RESULTS_V2).mkdir(parents=True, exist_ok=True)
    Path(RESULTS_V2, "hardware.json").write_text(json.dumps(hw, indent=2))
    _no_throttling()
    jobs = [(r, k) for r in runs.itertuples() for k in range(N_PROC)]
    order = np.random.default_rng(seed).permutation(len(jobs))   # interleave models and repeats
    raw = []
    for j in order:
        r, k = jobs[j]
        cmd = [sys.executable, "-m", "src.v2.efficiency", "--child", json.dumps(
            dict(variant=r.variant, family=r.family, ar=bool(r.ar), model_path=r.model_path,
                 n_features=int(r.n_features), basin=basin))]
        env = dict(os.environ)
        if r.family in ("rf", "xgb"):
            # trees are measured CPU-only; hiding the GPU stops XGBoost from creating a CUDA
            # context when it loads a model that was trained with device="cuda"
            env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2], env=env)
        if res.returncode != 0:
            print(f"{r.variant} [rep {k}]: FAILED\n{res.stderr[-2000:]}")
            continue
        d = json.loads(res.stdout.strip().splitlines()[-1])
        raw.append(dict(variant=r.variant, family=r.family, budget=budget, seed=seed, rep=k,
                        model_file_MB=os.path.getsize(r.model_path) / 2**20,
                        train_time_s=r.train_time_s, train_device=r.train_device, latency_basin=basin, **d))
        print(f"{r.variant} [rep {k}]: cpu1 {d['latency_cpu_single_ms']:.3f} ms, cpuB {d['latency_cpu_batch_ms']:.2f} ms",
              flush=True)
    raw = pd.DataFrame(raw)
    _merge_save(raw, Path(RESULTS_V2) / "efficiency_repeats.csv", budget, seed)
    aggregate(raw, budget, seed)


def aggregate(raw: pd.DataFrame, budget: int, seed: int):
    """Median over the measuring processes (+ min/max for latencies) -> efficiency.csv."""
    keys = ["variant", "family", "budget", "seed"]
    meas = [c for c in raw.columns if c.startswith(("latency_", "runtime_init", "model_load", "peak_process"))
            and pd.api.types.is_numeric_dtype(raw[c])]          # excludes latency_basin (a name)
    agg = raw.groupby(keys)[meas].median()
    for c in [c for c in meas if c.startswith("latency_") and not c.endswith("p90_ms")]:
        agg[c.replace("_ms", "_min_ms")] = raw.groupby(keys)[c].min()
        agg[c.replace("_ms", "_max_ms")] = raw.groupby(keys)[c].max()
    first = raw.groupby(keys)[["model_file_MB", "train_time_s", "train_device", "latency_basin", "batch_size",
                               "n_warmup", "n_reps", "cpu_threads"]].first()
    agg = first.join(agg).reset_index()
    agg["n_processes"] = raw.groupby(keys).size().values
    _merge_save(agg, Path(RESULTS_V2) / "efficiency.csv", budget, seed)
    print(agg.to_string(index=False))


def _merge_save(df, f, budget, seed):
    if f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[~((old.budget == budget) & (old.seed == seed))], df], ignore_index=True)
    df.to_csv(f, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--child", default=None)
    a = ap.parse_args()
    if a.child:
        print(json.dumps(measure_one(**json.loads(a.child))))
    else:
        main(a.budget, a.seed)
