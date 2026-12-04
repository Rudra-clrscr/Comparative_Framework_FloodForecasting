"""Train GRU / LSTM / ME-LSTM variants on a shared basin list (equal-data budget).

Usage: python -m src.v2.train_dl_v2 --budget 30 --variants gru_forcing,lstm_ar --seeds 42,43,44

* Window for target day t: days t-364 .. t (forcing <= t; in *_ar variants the q_in channel
  on day d holds Q_{d-1}, so streamflow enters only up to t-1).
* Loss: MSE on per-basin normalised streamflow, missing targets excluded by the train mask.
* Early stopping: median per-basin NSE on the validation period of the SAME training basins,
  computed with src.evaluate.metrics.nse (the test metric); patience and epochs from v2.yaml.
* Training time = wall clock of the epoch loop incl. per-epoch validation; data loading excluded.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.evaluate.metrics import nse
from src.models.gru import GRUModel
from src.models.lstm import LSTMModel
from src.models.me_lstm import MELSTMModel
from src.v2.config_v2 import MODELS_V2, RESULTS_V2, SEQ_LEN, model_config, v2_settings, variants
from src.v2.features import dl_dynamic, load_frame, load_static, static_vector, train_mask
from src.v2.runs import append_run, budget_basins

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_STATIC = 9
DONE_SENTINEL = "TRAIN_DL_V2_COMPLETED_ALL_OUTPUTS_SAVED"


def build_model(family: str, n_dyn: int, n_static: int = N_STATIC) -> nn.Module:
    c = model_config(family)
    hs, nl, do = c["hidden_size"], c["num_layers"], c["dropout"]
    if family == "gru":
        return GRUModel(n_dyn, n_static, hs, nl, do)
    if family == "lstm":
        return LSTMModel(n_dyn, n_static, hs, nl, do)
    if family == "me_lstm":
        return MELSTMModel(n_dyn, n_static, c["static_embed_dim"], hs, nl, do)
    raise ValueError(family)


class WindowStore:
    """All basins' daily inputs as one (sum T, F) tensor on the device; windows are gathered
    by index arithmetic, never crossing a basin boundary (window_ok needs SEQ_LEN prior days)."""

    def __init__(self, frames, statics, ar: bool, device=DEVICE):
        xs, ys, offs, n = [], [], [], 0
        for df in frames:
            x = dl_dynamic(df, ar)
            xs.append(np.nan_to_num(x, nan=0.0))  # NaN forcing only inside masked-out windows
            ys.append(df["q_norm"].to_numpy(np.float32))
            offs.append(n)
            n += len(df)
        self.x = torch.from_numpy(np.concatenate(xs)).to(device)
        self.y = torch.from_numpy(np.nan_to_num(np.concatenate(ys), nan=0.0)).to(device)
        self.static = torch.from_numpy(np.stack(statics)).to(device)
        self.offsets = np.array(offs)
        self.frames = frames
        self.steps = torch.arange(-SEQ_LEN + 1, 1, device=device)

    def positions(self, mask_fn):
        pos, bix = [], []
        for i, df in enumerate(self.frames):
            p = np.flatnonzero(mask_fn(df))
            pos.append(p + self.offsets[i])
            bix.append(np.full(len(p), i))
        return (torch.from_numpy(np.concatenate(pos)).to(DEVICE),
                torch.from_numpy(np.concatenate(bix)).to(DEVICE))

    def batch(self, pos, bix):
        return self.x[pos[:, None] + self.steps], self.static[bix], self.y[pos]


@torch.no_grad()
def predict_positions(model, store, pos, bix, batch_size):
    model.eval()
    out = []
    for i in range(0, len(pos), batch_size):
        x, s, _ = store.batch(pos[i:i + batch_size], bix[i:i + batch_size])
        with autocast("cuda", enabled=DEVICE.type == "cuda"):
            out.append(model(x, s).float())
    return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


def median_basin_nse(model, store, pos, bix, batch_size):
    pred = predict_positions(model, store, pos, bix, batch_size)
    obs = store.y[pos].cpu().numpy()
    b = bix.cpu().numpy()
    vals = [nse(obs[b == i], pred[b == i]) for i in np.unique(b)]
    return float(np.nanmedian(vals))


def train_one(variant, family, ar, budget, seed, store, tr, va, s):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    c = model_config(family)
    dl = s["dl_training"]
    epochs, patience, bs, ebs = dl["epochs"], dl["patience"], dl["batch_size"], dl["eval_batch_size"]
    model = build_model(family, store.x.shape[1]).to(DEVICE)
    opt = Adam(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = CosineAnnealingLR(opt, T_max=epochs)
    scaler = GradScaler("cuda", enabled=DEVICE.type == "cuda")
    crit = nn.MSELoss()
    tag = f"{variant}_N{budget}_s{seed}"
    hist_dir = Path(RESULTS_V2) / "dl_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    best, best_ep, bad = -np.inf, 0, 0
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    t_start = time.perf_counter()
    with open(hist_dir / f"{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "train_loss", "val_nse_median", "lr", "elapsed_s"])
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(tr[0]), device=DEVICE, generator=gen)
            tot, n = 0.0, 0
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                x, st, y = store.batch(tr[0][idx], tr[1][idx])
                opt.zero_grad(set_to_none=True)
                with autocast("cuda", enabled=DEVICE.type == "cuda"):
                    loss = crit(model(x, st).float(), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(idx)
                n += len(idx)
            val = median_basin_nse(model, store, va[0], va[1], ebs)
            lr = opt.param_groups[0]["lr"]
            sched.step()
            w.writerow([ep, f"{tot / n:.6f}", f"{val:.5f}", f"{lr:.3e}", f"{time.perf_counter() - t_start:.1f}"])
            fh.flush()
            print(f"  {tag} ep {ep:2d} loss {tot / n:.4f} val_nse_med {val:.4f}", flush=True)
            if val > best:
                best, best_ep, bad = val, ep, 0
                torch.save(model.state_dict(), Path(MODELS_V2) / f"{tag}.pt")
            else:
                bad += 1
                if bad >= patience:
                    break
    secs = time.perf_counter() - t_start
    append_run(dict(variant=variant, family=family, ar=ar, budget=budget, seed=seed,
                    model_path=str(Path(MODELS_V2) / f"{tag}.pt"), train_time_s=secs,
                    n_train_rows=len(tr[0]), n_val_rows=len(va[0]), n_features=store.x.shape[1],
                    epochs_run=ep, best_epoch=best_ep, best_val_nse=best,
                    n_params=sum(p.numel() for p in model.parameters()),
                    train_device=str(DEVICE)))
    print(f"{tag}: {secs:.0f}s, best val median NSE {best:.4f} @ epoch {best_ep}/{ep}", flush=True)


def main(budget, which=None, seeds=None):
    s = v2_settings()
    allv = {k: v for k, v in variants().items() if v[0] in ("gru", "lstm", "me_lstm")}
    which = which or list(allv)
    seeds = seeds or s["dl_seeds"]
    basins = budget_basins(budget)
    static_df = load_static()
    frames = [load_frame(b) for b in basins]
    statics = [static_vector(static_df, b, N_STATIC) for b in basins]
    Path(MODELS_V2).mkdir(parents=True, exist_ok=True)
    for ar in sorted({allv[v][1] for v in which}):
        store = WindowStore(frames, statics, ar)
        tr = store.positions(lambda df: train_mask(df, "train"))
        va = store.positions(lambda df: train_mask(df, "val"))
        print(f"[{'ar' if ar else 'forcing'}] {len(basins)} basins, {len(tr[0])} train / {len(va[0])} val windows, "
              f"{store.x.shape[1]} dynamic inputs, device {DEVICE}", flush=True)
        for v in [v for v in which if allv[v][1] == ar]:
            for seed in seeds:
                train_one(v, allv[v][0], ar, budget, seed, store, tr, va, s)
        del store
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke runs only)")
    a = ap.parse_args()
    if a.epochs:
        v2_settings()["dl_training"]["epochs"] = a.epochs
    main(a.budget, a.variants.split(",") if a.variants else None,
         [int(x) for x in a.seeds.split(",")] if a.seeds else None)
    # torch 2.14.1+cu130 on Windows: a process that ran a cuDNN GRU/LSTM in train mode with
    # inter-layer dropout terminates with 0xC0000409 when it exits, even via TerminateProcess,
    # after all outputs are written and closed. Reproduced with bare nn.GRU(..., dropout=0.4);
    # eval mode or dropout=0 exit cleanly. run_v2.py accepts that one exit code for this step
    # only when the sentinel below was printed, i.e. after every model and log was saved.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(DONE_SENTINEL, flush=True)
