"""Phase 1 audit scan (read-only). Usage, from repo root:
    python scripts/audit_scan.py . results/v2/audit
Reconstructs the v1 training-basin subsets with the same code paths as
src/train/train_{rf,xgb,dl}.py (seed 42) and scans every processed basin for
date gaps, column consistency and the v1 DL vs tree evaluation windows.
Reads parquet/txt only; unpickles nothing.
Caveat: the reconstruction matches v1 only if numpy Generator.choice and
random.sample produce the same draws as in the v1 environment.
"""
import sys, random, json
from pathlib import Path
import numpy as np, pandas as pd
root = Path(sys.argv[1]); P = root/"data/processed"; out = Path(sys.argv[2])
basins = [l.strip() for l in open(root/"data/metadata/basin_list.txt") if l.strip()]
print("basin_list:", len(basins))
# --- reconstruct v1 training subsets (same code paths as train_*.py) ---
def ml_pick(split, k):
    files = sorted((P/split).glob("*_tabular.parquet"))
    idx = np.random.default_rng(42).choice(len(files), k, replace=False)
    return [files[i].name.replace("_tabular.parquet","") for i in sorted(idx)]
rf = ml_pick("train", 50); xgb = ml_pick("train", 200); xgb_val = ml_pick("val", 200)
random.seed(42); dl = random.sample(basins, 30)
sets = {"rf":set(rf),"xgb":set(xgb),"dl":set(dl)}
print("train sets: rf", len(rf), "xgb", len(xgb), "dl", len(dl))
print("overlap rf&xgb", len(sets["rf"]&sets["xgb"]), "rf&dl", len(sets["rf"]&sets["dl"]), "xgb&dl", len(sets["xgb"]&sets["dl"]))
print("xgb train set == xgb val set:", set(xgb)==set(xgb_val))
union = sets["rf"]|sets["xgb"]|sets["dl"]; print("union of training basins:", len(union), "-> held-out:", len(basins)-len(union))
json.dump({k:sorted(v) for k,v in sets.items()}, open(out/"v1_train_basins_reconstructed.json","w"), indent=0)
# --- per-basin scan ---
rows=[]; ref_cols=None; col_mismatch=0
for i,b in enumerate(basins):
    r={"basin":b}
    s = pd.read_parquet(P/"test"/f"{b}.parquet")
    t = pd.read_parquet(P/"test"/f"{b}_tabular.parquet")
    if ref_cols is None: ref_cols=list(t.columns)
    if list(t.columns)!=ref_cols: col_mismatch+=1
    for split in ["train","val","test"]:
        x = s if split=="test" else pd.read_parquet(P/split/f"{b}.parquet", columns=["streamflow"])
        d = pd.Series(x.index).diff().dt.days
        r[f"{split}_rows"]=len(x); r[f"{split}_gaps"]=int((d>1).sum())
    r["test_weather_nan_rows"]=int(s[["total_precipitation_sum","temperature_2m_mean"]].isna().any(axis=1).sum())
    r["dl_n_eval"]=max(0,len(s)-365); r["ml_n_eval"]=len(t.dropna())
    r["dl_first"]=s.index[365].date() if len(s)>365 else None
    r["ml_first"]=t.dropna().index.min().date() if len(t.dropna()) else None
    rows.append(r)
    if i%1000==0: print(" scanned", i, flush=True)
df=pd.DataFrame(rows); df.to_csv(out/"v1_basin_scan.csv", index=False)
print("tabular column-order mismatches vs first basin:", col_mismatch)
for sp in ["train","val","test"]:
    print(f"{sp}: basins with date gaps {int((df[sp+'_gaps']>0).sum())}, total gaps {int(df[sp+'_gaps'].sum())}")
print("basins with weather NaN rows in test:", int((df.test_weather_nan_rows>0).sum()))
print("DL eval basin-days:", int(df.dl_n_eval.sum()), " ML eval basin-days:", int(df.ml_n_eval.sum()))
print("basins where DL can't predict (<=365 test rows):", int((df.dl_n_eval==0).sum()))
print("DL first eval date (mode):", df.dl_first.mode().iat[0], " ML first eval date (mode):", df.ml_first.mode().iat[0])
print("test rows describe:", df.test_rows.describe().round(0).to_dict())
