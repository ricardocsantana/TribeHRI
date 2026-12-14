#!/usr/bin/env python
"""Does the KIND of motion, not its amount, predict transfer cost in Marseille?

`code/facemesh_ne_dose.py` found that head-to-expression ratio separates NeuroEngage's two
conditions far more sharply than any magnitude does: human 2.65, robot 1.46, Welch t = +13.31.
That ratio is scale-free twice over -- both terms are already in inter-ocular units -- and it
describes the SHAPE of a partner's motion rather than how much of it there was, which is the
quantity the amplitude-equalised dynamic arm would preserve and the supply account cannot
express.

So: regress Marseille transfer cost on the per-participant gap in head-to-expression ratio,
alongside the magnitude gaps, and see which survives together.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

TRIBE = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
OUT = TRIBE / "outputs" / "net_contrasts"

motion = pd.read_csv(OUT / "facemesh_motion_per_subject.csv")
cost = pd.read_csv(TRIBE / "outputs" / "dose_response" / "per_subject.csv")
cost = cost[cost["modality"] == "video"].set_index("subject")
embedding_gap = cost["log_ratio"]
cost = cost["transfer_cost"]

print("head-to-expression ratio by corpus and condition:")
for corpus in ("Marseille", "NeuroEngage"):
    for condition in ("human", "robot"):
        sub = motion[(motion["corpus"] == corpus) & (motion["condition"] == condition)]
        ratio = sub["rigid"] / sub["nonrigid"]
        print(f"    {corpus:12s} {condition:6s} median {ratio.median():.2f}  n {len(ratio)}")

mar = motion[motion["corpus"] == "Marseille"]
wide = {m: mar.pivot(index="subject", columns="condition", values=m).dropna()
        for m in ("total", "rigid", "nonrigid")}
shape_h = wide["rigid"]["human"] / wide["nonrigid"]["human"]
shape_r = wide["rigid"]["robot"] / wide["nonrigid"]["robot"]
predictors = {
    "shape gap (head:expr)": np.log(shape_h / shape_r),
    "total gap":             np.log(wide["total"]["human"] / wide["total"]["robot"]),
    "head gap":              np.log(wide["rigid"]["human"] / wide["rigid"]["robot"]),
    "embedding variance gap": embedding_gap,
}
shared = sorted(set.intersection(*(set(v.index) for v in predictors.values()), set(cost.index)))
y = cost.loc[shared].to_numpy()
print(f"\nMarseille, n = {len(shared)}, transfer cost regressed on:")
for name, series in predictors.items():
    x = series.loc[shared].to_numpy()
    r, p = stats.pearsonr(x, y); rho, p_rho = stats.spearmanr(x, y)
    print(f"    {name:24s} r {r:+.3f} (p {p:.4f})   rho {rho:+.3f} (p {p_rho:.4f})")

print("\njoint model, shape gap against the embedding variance gap:")
X = np.column_stack([np.ones(len(y)), predictors["shape gap (head:expr)"].loc[shared],
                     predictors["embedding variance gap"].loc[shared]])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta; dof = len(y) - X.shape[1]
se = np.sqrt(np.diag(np.linalg.pinv(X.T @ X)) * (resid @ resid) / dof)
for name, b, s in zip(["intercept", "shape gap", "embedding gap"], beta, se):
    t = b / s
    print(f"    {name:16s} beta {b:+.4f}  t {t:+.2f}  p {2*stats.t.sf(abs(t), dof):.4f}")
print(f"    R^2 {1 - (resid @ resid)/((y - y.mean()) @ (y - y.mean())):.3f}")
