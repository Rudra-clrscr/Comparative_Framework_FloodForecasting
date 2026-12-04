"""One-command v2 pipeline (Windows-friendly; `make v2` calls this).

    python run_v2.py                 # full run: preprocess -> train all budgets -> evaluate -> efficiency
                                     #           -> diagnostics -> plots
    python run_v2.py --smoke         # <=10 basins, budget 5, 2 epochs, 1 DL seed, separate output tree
    python run_v2.py --steps train_dl --budgets 30      # run selected steps only

Every step's stdout/stderr is written to <results>/logs/<step>.log.
Steps: preprocess, config, train_trees, train_dl, evaluate, efficiency, diagnose, plots
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALL_STEPS = ["preprocess", "config", "train_trees", "train_dl", "evaluate", "efficiency", "diagnose", "plots"]


WIN_CUDNN_DROPOUT_EXIT = 3221226505   # 0xC0000409, see the note at the end of src/v2/train_dl_v2.py
DL_SENTINEL = "TRAIN_DL_V2_COMPLETED_ALL_OUTPUTS_SAVED"


def run(step, cmd, env, logdir):
    logdir.mkdir(parents=True, exist_ok=True)
    log = logdir / f"{step}.log"
    print(f"\n=== {step}: {' '.join(cmd)}  (log: {log})", flush=True)
    t0 = time.time()
    saw_sentinel = False
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            saw_sentinel |= line.strip() == DL_SENTINEL
            fh.write(line)
            fh.flush()
            print(line, end="", flush=True)
        rc = p.wait()
        if step == "train_dl" and rc == WIN_CUDNN_DROPOUT_EXIT and saw_sentinel:
            fh.write("### known Windows cuDNN-dropout exit crash after completion sentinel; treated as success\n")
            rc = 0
        fh.write(f"### exit {rc} after {time.time() - t0:.0f}s\n")
    if rc != 0:
        sys.exit(f"step {step} failed (exit {rc}); see {log}")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", default=",".join(ALL_STEPS))
    ap.add_argument("--budgets", default=None, help="comma list; default from configs/v2.yaml")
    ap.add_argument("--force_preprocess", action="store_true")
    ap.add_argument("--eval_heldout", type=int, default=None,
                    help="evaluate all training basins + this many seeded-random held-out basins (default: all)")
    a = ap.parse_args()

    env = dict(os.environ)
    py = sys.executable
    extra_dl, eval_args, diag_args, pre_args = [], [], [], []
    if a.smoke:
        env["FLOOD_V2_DATA"] = str(ROOT / "data" / "processed_v2_smoke")
        env["FLOOD_V2_META"] = str(ROOT / "data" / "metadata_v2_smoke")
        env["FLOOD_V2_RESULTS"] = str(ROOT / "results" / "v2_smoke")
        budgets = [5]
        extra_dl = ["--epochs", "2", "--seeds", "42"]
        pre_args = ["--limit", "10"]
        diag_args = ["--max_heldout", "5"]
    else:
        sys.path.insert(0, str(ROOT))
        from src.v2.config_v2 import v2_settings
        budgets = v2_settings()["budgets"]
    if a.budgets:
        budgets = [int(x) for x in a.budgets.split(",")]
    if a.eval_heldout is not None:
        eval_args += ["--n_heldout", str(a.eval_heldout)]
    results = Path(env.get("FLOOD_V2_RESULTS", ROOT / "results" / "v2"))
    meta = Path(env.get("FLOOD_V2_META", ROOT / "data" / "metadata_v2"))
    logs = results / "logs"
    steps = a.steps.split(",")
    times = {}

    if "preprocess" in steps:
        if a.force_preprocess or not (meta / "basin_list.txt").exists():
            times["preprocess"] = run("preprocess", [py, "-m", "src.v2.preprocess_v2", *pre_args], env, logs)
        else:
            print(f"=== preprocess: skipped ({meta / 'basin_list.txt'} exists; use --force_preprocess)")
    if "config" in steps:
        times["config"] = run("config", [py, "-m", "src.v2.run_config"], env, logs)
    for b in budgets:
        if "train_trees" in steps:
            times[f"train_trees_N{b}"] = run("train_trees", [py, "-m", "src.v2.train_trees", "--budget", str(b)], env, logs)
        if "train_dl" in steps:
            times[f"train_dl_N{b}"] = run("train_dl", [py, "-m", "src.v2.train_dl_v2", "--budget", str(b), *extra_dl],
                                          env, logs)
    if "evaluate" in steps:
        times["evaluate"] = run("evaluate", [py, "-m", "src.v2.evaluate_v2", *eval_args], env, logs)
    if "efficiency" in steps:
        for b in budgets:
            times[f"efficiency_N{b}"] = run("efficiency", [py, "-m", "src.v2.efficiency", "--budget", str(b)], env, logs)
    if "diagnose" in steps:
        if not a.smoke:
            times["diagnose_v1"] = run("diagnose", [py, "scripts/diagnose_dl.py", "v1", *diag_args], env, logs)
        for b in budgets:
            times[f"diagnose_v2_N{b}"] = run("diagnose", [py, "scripts/diagnose_dl.py", "v2", "--budget", str(b),
                                                         *diag_args], env, logs)
    if "plots" in steps:
        times["plots"] = run("plots", [py, "-m", "src.v2.plots_v2"], env, logs)
    print("\nStep wall-clock times (s):")
    for k, v in times.items():
        print(f"  {k:24s} {v:8.0f}")
    with open(logs / "step_times.csv", "a", encoding="utf-8") as fh:
        for k, v in times.items():
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{'smoke' if a.smoke else 'full'},{k},{v:.1f}\n")


if __name__ == "__main__":
    main()
