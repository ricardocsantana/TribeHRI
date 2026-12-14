import glob, numpy as np
from scipy import stats
def load(cell):
    per = {}
    for f in sorted(glob.glob(f"interpretability/{cell}/shapley_modality/*/fold-*/shapley_by_subject.npz")):
        d = np.load(f, allow_pickle=True); co = [str(c) for c in d["coalitions"]]
        e = co.index(""); full = max(range(16), key=lambda i: len(co[i].split(",")) if co[i] else 0)
        for s, row in zip(d["subjects"], d["coalition_values"]):
            z = np.arctanh(np.clip(row[[e, full]], -0.999999, 0.999999))
            per.setdefault(str(s).split("-",1)[-1] if str(s).startswith(("mar-","ne-")) else str(s), []).append(np.nanmean(z, axis=1))
    subs = sorted(per); return subs, np.array([np.mean(per[s], 0) for s in subs])  # (n,2): empty, full
for col in ["ne_h", "ne_r", "mar_h", "mar_r"]:
    so, o = load(f"pooled_{col}_own"); sj, j = load(f"pooled_{col}_joint")
    assert so == sj
    fo, fj = o[:,0], j[:,0]; io, ij = o[:,1]-o[:,0], j[:,1]-j[:,0]
    raw = (j[:,1]-o[:,1]).mean(); fl = (fj-fo).mean()
    p_in = stats.ttest_rel(ij, io).pvalue; p_fl = stats.ttest_rel(fj, fo).pvalue
    print(f"{col}: floor {fo.mean():+.4f} -> {fj.mean():+.4f} (p={p_fl:.3f}), share of raw gain {fl/raw*100:5.1f}% | input gain {(ij-io).mean():+.4f} p={p_in:.3f} | raw gain dz {raw:+.4f} n={len(so)}")
