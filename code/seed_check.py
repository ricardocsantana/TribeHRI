#!/usr/bin/env python
"""Fig 2b seed check: Rauchbauer held-out-participant deficits per seed (33 = block b in outputs/transfer,
34-37 in outputs/transfer_seeds/s<seed>) and on the seed average (per subject, mean Fisher-z over seeds).
Also verifies each transfer fold loaded its own seed's checkpoint (run_summary.json)."""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

T = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
SEEDS = [33, 34, 35, 36, 37]
CELLS = {"h2h": "mar_hh_loso_avgsubj", "r2h": "s2mar_rev_zeroshot_mar_hh",
         "h2r": "s1mar_zeroshot_marseille_robot", "r2r": "s2_mar_robot_avgsubj"}
def base(s): return T / "outputs/transfer" if s == 33 else T / "outputs/transfer_seeds" / f"s{s}"

def subj(s, cond):
    files = sorted(glob.glob(str(base(s) / cond / "fold-*/metrics.csv")))
    assert len(files) == 5, (s, cond, len(files))
    df = pd.concat(pd.read_csv(f) for f in files)
    df = df[(df.metric == "vertexwise_correlation") & (df.network.astype(str) == "all") & (df.eval_state == "all")]
    assert (df.seed == s).all(), (s, cond, df.seed.unique())
    return np.arctanh(df.groupby("subject")["value"].mean())

# provenance: checkpoint path recorded per transfer fold
for s in SEEDS[1:]:
    for cond in CELLS.values():
        for f in sorted(glob.glob(str(base(s) / cond / "fold-*/run_summary.json"))):
            txt = open(f).read()
            assert f"_s{s}/fold-" in txt, ("checkpoint not seed-specific", f)
print("provenance OK: every seed 34-37 transfer fold names its own _s<seed> checkpoint")

Z = {s: {k: subj(s, c) for k, c in CELLS.items()} for s in SEEDS}

def test(d):
    t, p = stats.ttest_1samp(d, 0)
    return d.mean(), d.mean() / d.std(ddof=1), p, int((d > 0).sum()), len(d)

rows = []
def contrasts(label, z):
    hu = z["h2h"].index.intersection(z["r2h"].index); ro = z["r2r"].index.intersection(z["h2r"].index)
    dh = (z["h2h"][hu] - z["r2h"][hu]).values; dr = (z["r2r"][ro] - z["h2r"][ro]).values
    rel = lambda a, b: np.tanh(a).mean() / np.tanh(b).mean() - 1
    mh, dzh, ph, nh, Nh = test(dh); mr, dzr, pr, nr, Nr = test(dr)
    tt = stats.ttest_ind(dh, dr)  # independent cohorts (13 vs 12)
    rows.append(dict(seed=label,
        mean_r_h2h=np.tanh(z["h2h"]).mean(), mean_r_r2h=np.tanh(z["r2h"]).mean(),
        mean_r_r2r=np.tanh(z["r2r"]).mean(), mean_r_h2r=np.tanh(z["h2r"]).mean(),
        human_drop_pct=100 * rel(z["r2h"][hu], z["h2h"][hu]), human_dz=mh, human_d_z=dzh, human_p=ph, human_n=f"{nh}/{Nh}",
        robot_drop_pct=100 * rel(z["h2r"][ro], z["r2r"][ro]), robot_dz=mr, robot_d_z=dzr, robot_p=pr, robot_n=f"{nr}/{Nr}",
        asym=mh - mr, asym_p_welch_free=tt.pvalue))
for s in SEEDS: contrasts(str(s), Z[s])
avg = {k: pd.concat([Z[s][k] for s in SEEDS], axis=1).mean(axis=1) for k in CELLS}
contrasts("mean5", avg)
out = pd.DataFrame(rows)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print(out.round(4).to_string(index=False))
# seed-to-seed spread of each cell mean (r)
print("cell-mean SD across seeds:", {k: round(float(np.std([np.tanh(Z[s][k]).mean() for s in SEEDS], ddof=1)), 4) for k in CELLS})
out.to_csv(T / "outputs/net_of_floor/arr_fig2b_seeds.csv", index=False); print("wrote outputs/net_of_floor/arr_fig2b_seeds.csv")
