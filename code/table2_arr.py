import glob, numpy as np, pandas as pd
from scipy import stats
ROWS = {"Marseille pooled": {"MAR human": "mar_pooled_b2h_avgsubj", "MAR robot": "mar_pooled_b2r_avgsubj", "NE human": "mar_pooled_loso_ne_hh", "NE robot": "mar_pooled_loso_ne_hr"},
        "NeuroEngage pooled": {"MAR human": "ne_pooled_loso_mar_hh", "MAR robot": "ne_pooled_loso_mar_hr", "NE human": "ne_pooled_b2h_avgsubj", "NE robot": "ne_pooled_b2r_avgsubj"},
        "Both corpora pooled": {"MAR human": "mar_ne_loso_mar_hh", "MAR robot": "mar_ne_loso_mar_hr", "NE human": "mar_ne_loso_ne_hh", "NE robot": "mar_ne_loso_ne_hr"}}
OWN = {"MAR human": "Marseille pooled", "MAR robot": "Marseille pooled", "NE human": "NeuroEngage pooled", "NE robot": "NeuroEngage pooled"}
OTHER = {"MAR human": "NeuroEngage pooled", "MAR robot": "NeuroEngage pooled", "NE human": "Marseille pooled", "NE robot": "Marseille pooled"}
def subj(c):
    fs = sorted(glob.glob(f"transfer/{c}/fold-*/metrics.csv")); assert len(fs) == 5, c
    df = pd.concat(pd.read_csv(f) for f in fs)
    df = df[(df.metric == "vertexwise_correlation") & (df.network.astype(str) == "all") & (df.eval_state == "all")]
    s = df.groupby("subject")["value"].mean(); s.index = [i.split("-",1)[1] if i.startswith(("mar-","ne-")) else i for i in s.index]
    return s
V = {r: {c: subj(n) for c, n in cols.items()} for r, cols in ROWS.items()}
ref = pd.read_csv("paper_stats/loso_bigtable_cells.csv").set_index(["row","column"])
print("CELLS  arrhenius mean±sem (n)   | berzelius")
for r in ROWS:
    print(r.ljust(20), "  ".join(f"{V[r][c].mean():.3f}±{V[r][c].sem():.3f}({len(V[r][c])}) [{ref.loc[(r,c),'mean_r']:.3f}]" for c in ROWS[r]))
rc = pd.read_csv("paper_stats/loso_bigtable.csv").set_index(["column","contrast"])
print("\nCONTRASTS  arrhenius: pct, dz, p, better/n   | berzelius")
for c in ROWS["Marseille pooled"]:
    for name, a, b in [("own - other corpus", OWN[c], OTHER[c]), ("joint - own corpus", "Both corpora pooled", OWN[c])]:
        L, R = V[a][c], V[b][c]; i = L.index.intersection(R.index); d = np.arctanh(L[i]) - np.arctanh(R[i])
        t, p = stats.ttest_1samp(d, 0); pct = 100 * (L[i].mean() / R[i].mean() - 1)
        key = (c, name) if (c, name) in rc.index else None
        rr = rc.loc[key] if key else None
        print(f"{c:10s} {name:20s} {pct:+6.1f}% dz={d.mean():+.4f} p={p:.4f} {int((d>0).sum())}/{len(d)}   | " + (f"{rr.pct:+6.1f}% dz={rr.delta_z:+.4f} p={rr.p:.4f} {int(rr.better)}/{int(rr.n)}" if rr is not None else "-"))
print(rc.index.get_level_values(1).unique().tolist())
