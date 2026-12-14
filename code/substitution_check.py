#!/usr/bin/env python
"""Volume-matched substitution: at a fixed budget, what does swapping half the matched
partner's runs for the other partner's cost?

`m2h`/`m2r` train on a 50/50 mix at the same total volume as the pure arm and are tested on
the same held-out runs, so the contrast isolates COMPOSITION rather than quantity. The config
notes floor-rounding leaves the mixed arms slightly smaller (221 runs against 230), which
makes the comparison conservative in the direction of the mixed arm.

Selection is by (condition, dataset): `marseille_paired_h2h` and `r2r` each appear under a
second condition (`dual_audio_linear_fusion_random_init`) and a dataset-only selector mixes
them.
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
spec = importlib.util.spec_from_file_location("paper_stats", ROOT / "code" / "paper_stats.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
rng = np.random.default_rng(ps.SEED)

CONDITION = "full_train_dual_audio_linear_fusion"
frame = pd.read_csv(ROOT / "outputs" / "tables" / "state2hz_ft_subject_means.csv")
frame = frame[(frame["condition"] == CONDITION) & (frame["metric"] == "vertexwise_correlation")
              & (frame["network"] == "all") & (frame["eval_state"] == "all")]

def arm(dataset):
    sub = frame[frame["dataset"] == dataset]
    if sub.empty:
        raise SystemExit(f"no rows for {dataset}")
    return sub.set_index("subject")["value"].astype(float).sort_index()

for label, mixed, pure in (("predicting human", "marseille_paired_m2h", "marseille_paired_h2h"),
                           ("predicting robot", "marseille_paired_m2r", "marseille_paired_r2r")):
    a, b = arm(mixed), arm(pure)
    shared = sorted(set(a.index) & set(b.index))
    za, zb = ps.z(a.loc[shared].to_numpy()), ps.z(b.loc[shared].to_numpy())
    d = za - zb
    t, p = stats.ttest_rel(za, zb)
    lo, hi = ps.boot_ci(d, 0.95, rng)
    p_tost, equivalent = ps.tost(d, ps.MARGIN)
    print(f"\nvolume-matched mix vs pure, {label}  (Marseille, held-out runs, n={len(shared)})")
    print(f"    mixed {np.tanh(za.mean()):.4f}   pure {np.tanh(zb.mean()):.4f}")
    print(f"    delta z {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  {100*d.mean()/abs(zb.mean()):+.1f}%"
          f"   t {t:+.2f}  p {p:.4f}  d_z {d.mean()/d.std(ddof=1):+.2f}  "
          f"mixed better {int((d > 0).sum())}/{len(d)}")
    print(f"    TOST at {ps.MARGIN}: p {p_tost:.4g} -> "
          f"{'EQUIVALENT to zero' if equivalent else 'not equivalence-established'}")
