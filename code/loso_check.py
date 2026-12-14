#!/usr/bin/env python
"""Block b check: Fig 2b/2c held-out-participant deficits from Arrhenius transfer metrics,
side by side with the Berzelius reference outputs/paper_stats/contrasts.csv.
Subject value = mean over that subject's run rows of vertexwise_correlation (network all,
eval_state all), then Fisher-z, as paper_stats.load()+z()."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

T = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
CELLS = {
    "mar_loso_h2h": "mar_hh_loso_avgsubj", "mar_loso_r2h": "s2mar_rev_zeroshot_mar_hh",
    "mar_loso_h2r": "s1mar_zeroshot_marseille_robot", "mar_loso_r2r": "s2_mar_robot_avgsubj",
    "ne_loso_h2h": "ne_hh_loso_avgsubj", "ne_loso_r2h": "s2rev_zeroshot_dialog2brain",
    "ne_loso_h2r": "ne_hh_loso_zeroshot_ne_robot", "ne_loso_r2r": "s2_ne_robot_avgsubj",
}
CONTRASTS = [("mar_loso_deficit_human", "mar_loso_h2h", "mar_loso_r2h"),
             ("mar_loso_deficit_robot", "mar_loso_r2r", "mar_loso_h2r"),
             ("ne_loso_deficit_human", "ne_loso_h2h", "ne_loso_r2h"),
             ("ne_loso_deficit_robot", "ne_loso_r2r", "ne_loso_h2r")]

def subj(cond):
    files = sorted(glob.glob(str(T / "outputs/transfer" / cond / "fold-*/metrics.csv")))
    df = pd.concat(pd.read_csv(f) for f in files)
    df = df[(df.metric == "vertexwise_correlation") & (df.network.astype(str) == "all") & (df.eval_state == "all")]
    return len(files), df.groupby("subject")["value"].mean()

S = {}
for k, c in CELLS.items():
    nf, S[k] = subj(c)
    print(f"{k:14s} {c:32s} folds={nf} n_subj={len(S[k])} mean_r={S[k].mean():.4f}")

ref = pd.read_csv(T / "outputs/paper_stats/contrasts.csv").set_index("contrast")
rows = []
for name, a, b in CONTRASTS:
    idx = S[a].index.intersection(S[b].index)
    L, R = S[a][idx].values, S[b][idx].values
    d = np.arctanh(L) - np.arctanh(R)
    t, p = stats.ttest_1samp(d, 0)
    rr = ref.loc[name]
    rows.append(dict(contrast=name, n=len(d), left_r=L.mean(), right_r=R.mean(),
                     rel=(L.mean() - R.mean()) / R.mean(), dz=d.mean(), d_z=d.mean() / d.std(ddof=1),
                     t=t, p=p, n_fav=int((d > 0).sum()),
                     ref_rel=rr.relative_change, ref_dz=rr.mean_dz, ref_d_z=rr.effect_size,
                     ref_p=rr.p, ref_n_fav=int(rr.n_favouring_left)))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.round(4).to_string(index=False))
dst = T / "outputs/net_of_floor/arr_loso_deficits.csv"
out.to_csv(dst, index=False); print("wrote", dst)
