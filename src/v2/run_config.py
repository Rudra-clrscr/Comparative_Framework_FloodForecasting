"""Write results/v2/run_config.json: commit, library versions, hardware, seeds, all settings."""
import datetime as dt
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from src.utils.config import BASE_DIR
from src.v2.config_v2 import (DATA_START, PERIODS, RESULTS_V2, SEQ_LEN, model_config, v2_settings,
                              variants)


def _git(*args):
    try:
        r = subprocess.run(["git", "-c", f"safe.directory={Path(BASE_DIR).as_posix()}", *args],
                           cwd=BASE_DIR, capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else f"unavailable: {r.stderr.strip()[:200]}"
    except Exception as e:  # git missing
        return f"unavailable: {e}"


def write(extra: dict = None) -> dict:
    from src.v2.efficiency import hardware
    libs = {}
    for p in ["numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "xgboost", "torch", "matplotlib",
              "pyyaml", "psutil", "joblib"]:
        try:
            libs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            libs[p] = None
    cfg = {
        "written_at": dt.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_files": _git("status", "--porcelain"),
        "python": sys.version,
        "libraries": libs,
        "hardware": hardware(),
        "periods": PERIODS,
        "data_start_incl_warmup": DATA_START,
        "seq_len": SEQ_LEN,
        "input_convention": "forcing <= day t; past streamflow <= day t-1 (only *_ar variants); target Q_t observed",
        "v2_settings": v2_settings(),
        "variants": {k: {"family": f, "past_streamflow": ar} for k, (f, ar) in variants().items()},
        "model_configs": {f: model_config(f) for f in ["rf", "xgb", "gru", "lstm", "me_lstm"]},
    }
    if extra:
        cfg.update(extra)
    Path(RESULTS_V2).mkdir(parents=True, exist_ok=True)
    Path(RESULTS_V2, "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    return cfg


if __name__ == "__main__":
    write()
