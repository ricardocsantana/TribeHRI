#!/usr/bin/env python
"""Is fold 0 anomalous, or are its participants just hard?

Fold 0 is the weakest fold in two different LOSO columns (NeuroEngage human, Marseille
human).  Folds are built per corpus, so "fold 0" is a different set of people in each,
and a fold index that is weak in both is worth ruling out as a pipeline artefact before
it is read as data.

Three things separate the explanations:

  * absolute accuracy per fold in *each* arm.  If the matched arm is low for fold 0 while
    the mismatched arm is normal, its participants are hard to predict and both models
    suffer.  If the mismatched arm is unusually *high*, the transfer model is doing
    something special for those people and that is a pipeline question.
  * fold sizes and the training volume each fold implies.
  * per-subject run counts and timepoints, which is where a padded or truncated
    recording would show up (cf. code/input_padding_audit.py).

Read-only.  sbatch code/fold0_diagnosis.sbatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
TABLES = ROOT / "outputs" / "tables"
sys.path.insert(0, str(ROOT / "code"))
from paper_stats import ARMS  # noqa: E402

# The four arms of the two columns where fold 0 looked weak, matched first.
GROUPS = {
    "NeuroEngage human": ["ne_loso_h2h", "ne_loso_r2h"],
    "Marseille human": ["mar_loso_h2h", "mar_loso_r2h"],
    "NeuroEngage robot": ["ne_loso_r2r", "ne_loso_h2r"],
    "Marseille robot": ["mar_loso_r2r", "mar_loso_h2r"],
}


def arm_rows(arm: str) -> pd.DataFrame:
    prefix, dataset, condition = ARMS[arm]
    frame = pd.read_csv(TABLES / f"{prefix}_all_metrics.csv")
    rows = frame[(frame["dataset"] == dataset) & (frame["condition"] == condition)
                 & (frame["network"] == "all") & (frame["eval_state"] == "all")
                 & (frame["metric"] == "vertexwise_correlation")].copy()
    rows["z"] = np.arctanh(rows["value"].clip(-0.999999, 0.999999))
    return rows


def main() -> None:
    for title, arms in GROUPS.items():
        print(f"\n=== {title} ===")
        per_fold = {}
        for arm in arms:
            rows = arm_rows(arm)
            subject_fold = rows.groupby("subject")["fold"].first()
            subject_z = rows.groupby("subject")["z"].mean()
            table = pd.DataFrame({"fold": subject_fold, "z": subject_z})
            per_fold[arm] = table.groupby("fold")["z"].agg(["mean", "count"])
            print(f"  {arm:16s} per-fold mean r: " + "  ".join(
                f"f{int(f)}={np.tanh(r['mean']):+.4f}(n={int(r['count'])})"
                for f, r in per_fold[arm].iterrows()))

        matched, mismatched = arms
        merged = per_fold[matched].join(per_fold[mismatched], lsuffix="_m", rsuffix="_x")
        overall_m = per_fold[matched]["mean"].mean()
        overall_x = per_fold[mismatched]["mean"].mean()
        print("  deviation of each fold from that arm's own fold-average (Fisher-z):")
        for fold, row in merged.iterrows():
            print(f"    fold {int(fold)}: matched {row['mean_m'] - overall_m:+.4f}   "
                  f"mismatched {row['mean_x'] - overall_x:+.4f}")

        # Runs and timepoints per subject, for the fold that stands out.
        rows = arm_rows(matched)
        counts = rows.groupby(["fold", "subject"]).agg(
            runs=("run", "nunique"), timepoints=("n_timepoints", "median"))
        print("  runs / median timepoints per subject, by fold:")
        for fold, group in counts.groupby(level=0):
            runs = sorted(set(group["runs"]))
            times = sorted(set(group["timepoints"].astype(int)))
            print(f"    fold {int(fold)}: n={len(group):2d}  runs/subj={runs}  "
                  f"timepoints={times}")
        odd = counts[(counts["runs"] != counts["runs"].mode().iloc[0])
                     | (counts["timepoints"] != counts["timepoints"].mode().iloc[0])]
        print(f"  subjects departing from the modal run count or length: "
              f"{list(odd.index) if len(odd) else 'none'}")


if __name__ == "__main__":
    main()
