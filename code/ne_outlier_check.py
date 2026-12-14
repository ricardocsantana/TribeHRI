#!/usr/bin/env python
"""Are the two visually extreme NeuroEngage participants driving figure 2(c)?

Figure 2(c) shows two participants crossing steeply in opposite directions in the
held-out-participant NeuroEngage panel.  The draft attributes the human column's sign
("the mismatched model leads on the mean") to a single fold.  This checks both claims:
which participants the extremes are, which fold they sit in, and what the column does
with them removed -- leave-one-out and leave-the-pair-out, on Fisher-z as everywhere.

Read-only.  sbatch code/ne_outlier_check.sbatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
sys.path.insert(0, str(ROOT / "code"))
from paper_stats import ARMS, load, z  # noqa: E402

COLUMNS = {
    "NE human  (matched h2h vs mismatched r2h)": ("ne_loso_h2h", "ne_loso_r2h"),
    "NE robot  (matched r2r vs mismatched h2r)": ("ne_loso_r2r", "ne_loso_h2r"),
    "MAR human (matched h2h vs mismatched r2h)": ("mar_loso_h2h", "mar_loso_r2h"),
    "MAR robot (matched r2r vs mismatched h2r)": ("mar_loso_r2r", "mar_loso_h2r"),
}


def folds(arm: str) -> pd.Series:
    """Which fold each participant was held out in, for one arm."""
    prefix, dataset, condition = ARMS[arm]
    frame = pd.read_csv(ROOT / "outputs" / "tables" / f"{prefix}_all_metrics.csv")
    rows = frame[(frame["dataset"] == dataset) & (frame["condition"] == condition)
                 & (frame["network"] == "all") & (frame["eval_state"] == "all")
                 & (frame["metric"] == "vertexwise_correlation")]
    return rows.groupby("subject")["fold"].agg(lambda s: ",".join(sorted(set(map(str, s)))))


def summarise(differences: np.ndarray) -> str:
    n = len(differences)
    t, p = stats.ttest_1samp(differences, 0.0)
    d = differences.mean() / differences.std(ddof=1)
    return (f"n={n:3d}  mean dz={differences.mean():+.4f}  d_z={d:+.3f}  "
            f"t={t:+.3f}  p={p:.4f}  matched ahead {int((differences > 0).sum())}/{n}")


def main() -> None:
    for title, (matched, mismatched) in COLUMNS.items():
        left, right = load(*ARMS[matched]), load(*ARMS[mismatched])
        shared = sorted(set(left.index) & set(right.index))
        differences = pd.Series(
            z(left.loc[shared].to_numpy()) - z(right.loc[shared].to_numpy()), index=shared)
        fold = folds(matched)

        print(f"\n=== {title} ===")
        print("  all:            ", summarise(differences.to_numpy()))

        ordered = differences.sort_values()
        print("  most negative (mismatched wins by most):")
        for subject, value in ordered.head(3).items():
            print(f"    {subject:10s} dz={value:+.4f}  fold={fold.get(subject, '?')}  "
                  f"matched r={left[subject]:+.4f}  mismatched r={right[subject]:+.4f}")
        print("  most positive (matched wins by most):")
        for subject, value in ordered.tail(3).iloc[::-1].items():
            print(f"    {subject:10s} dz={value:+.4f}  fold={fold.get(subject, '?')}  "
                  f"matched r={left[subject]:+.4f}  mismatched r={right[subject]:+.4f}")

        # Drop the two extremes, one from each tail, and the single worst.
        pair = [ordered.index[0], ordered.index[-1]]
        print(f"  without {pair[0]} and {pair[1]} (both tails):")
        print("                  ", summarise(differences.drop(pair).to_numpy()))
        print(f"  without {ordered.index[0]} only (the negative tail):")
        print("                  ", summarise(differences.drop(ordered.index[0]).to_numpy()))

        # Fold-level: does one fold carry the column?
        by_fold = differences.to_frame("dz").join(fold.rename("fold"))
        print("  by fold:")
        for name, group in by_fold.groupby("fold"):
            print(f"    fold {name}: n={len(group):3d}  mean dz={group['dz'].mean():+.4f}  "
                  f"matched ahead {int((group['dz'] > 0).sum())}/{len(group)}")
        for name in sorted(set(by_fold["fold"].dropna())):
            rest = by_fold[by_fold["fold"] != name]["dz"].to_numpy()
            print(f"    drop fold {name}:", summarise(rest))


if __name__ == "__main__":
    main()
