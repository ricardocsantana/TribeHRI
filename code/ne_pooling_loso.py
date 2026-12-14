#!/usr/bin/env python
"""Does pooled training help NeuroEngage at LOSO, on both conditions?

Two different questions go by "pooled" in this project and they have different answers, so
both are computed here in the one regime the question was asked about -- held-out
participants.

  condition pooling   train on NeuroEngage's human AND robot conversations, test on each.
                      Compared against the model trained on that condition alone.
                      `outputs/paper_stats/contrasts.csv` has this contrast only for
                      held-out RUNS (accuracies ~.19), which is not the regime asked about.
  corpus pooling      add Marseille to NeuroEngage's training. Already in
                      `loso_bigtable.csv` as "joint - own corpus"; restated here so the two
                      sit side by side.

The condition-pooling arms come from two different split families -- the pooled columns are
evaluated on `neuroengage_pooled_b2*` and the single-condition arms on `dialog2brain_loso` /
`neuroengage_robot` -- so the pairing is by participant and the shared-subject count is
printed as the check that it is a like-for-like comparison.
"""
import importlib.util
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
spec = importlib.util.spec_from_file_location("paper_stats", ROOT / "code" / "paper_stats.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)
rng = np.random.default_rng(ps.SEED)

CONTRASTS = [
    ("condition pooling, predicting NE human",
     ("bigtable", "neuroengage_pooled_b2h", "ne_pooled_b2h_avgsubj"),
     ("transfer2", "dialog2brain_loso", "ne_hh_loso_avgsubj")),
    ("condition pooling, predicting NE robot",
     ("bigtable", "neuroengage_pooled_b2r", "ne_pooled_b2r_avgsubj"),
     ("transfer2", "neuroengage_robot", "s2_ne_robot_avgsubj")),
    ("corpus pooling, predicting NE human",
     ("bigtable", "neuroengage_pooled_b2h", "mar_ne_loso_ne_hh"),
     ("bigtable", "neuroengage_pooled_b2h", "ne_pooled_b2h_avgsubj")),
    ("corpus pooling, predicting NE robot",
     ("bigtable", "neuroengage_pooled_b2r", "mar_ne_loso_ne_hr"),
     ("bigtable", "neuroengage_pooled_b2r", "ne_pooled_b2r_avgsubj")),
]

for label, left_arm, right_arm in CONTRASTS:
    left, right = ps.load(*left_arm), ps.load(*right_arm)
    shared = sorted(set(left.index) & set(right.index))
    a, b = ps.z(left.loc[shared].to_numpy()), ps.z(right.loc[shared].to_numpy())
    d = a - b
    t, p = stats.ttest_rel(a, b)
    lo, hi = ps.boot_ci(d, 0.95, rng)
    p_tost, equivalent = ps.tost(d, ps.MARGIN)
    print(f"\n{label}")
    print(f"    pooled {np.tanh(a.mean()):.4f}   reference {np.tanh(b.mean()):.4f}   "
          f"n {len(shared)} (left {len(left)}, right {len(right)})")
    print(f"    delta z {d.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]   "
          f"{100*d.mean()/abs(b.mean()):+.1f}%   t {t:+.2f}  p {p:.4f}  "
          f"d_z {d.mean()/d.std(ddof=1):+.2f}  better {int((d > 0).sum())}/{len(d)}")
    print(f"    TOST at {ps.MARGIN}: p {p_tost:.4g}  -> "
          f"{'EQUIVALENT to zero' if equivalent else 'not equivalence-established'}")
