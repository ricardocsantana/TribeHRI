#!/usr/bin/env python
"""The NeuroEngage dose-response, with landmark motion as the predictor.

`code/ne_dose_response.py` ran this with the V-JEPA variance gap and `code/flow_accuracy.py`
with dense optical flow; neither resolved. Landmark motion is a third instrument, and the
first one that separates the partner's head from their expression -- which matters here
because the two robots differ mainly in head motion
(`code/facemesh_motion.py`: Marseille head ratio 2.67x, NeuroEngage 1.49x).

NeuroEngage is between-subject, so each participant has one partner and the predictor is that
partner's absolute motion rather than a within-person gap:

  robot cohort (n=19)   cost = z(r2r) - z(h2r). A robot that moved MORE should be better
                        reached by a human-trained model, so the predicted sign is NEGATIVE.
  human cohort (n=26)   cost = z(h2h) - z(r2h). Predicted POSITIVE.

Read with the caveat that killed the earlier attempt: NeuroEngage's transfer cost is ~0.01
with sd 0.027, so there is very little to explain, and a null here is weak evidence about
anything. Accuracy is regressed as well, since it at least varies -- though per-participant
accuracy has already refused to correlate with personality, head motion and optical flow.

Reads the per-subject table `code/facemesh_motion.py` already wrote; no re-extraction.
Isolated venv.  sbatch code/facemesh_ne_dose.sbatch
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TRIBE = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
TABLES = TRIBE / "outputs" / "tables"
OUT = TRIBE / "outputs" / "net_contrasts"
MEASURES = ("total", "rigid", "nonrigid")
LABELS = {"total": "total motion", "rigid": "head motion", "nonrigid": "expression"}

# (label, dataset, condition) exactly as paper_stats.ARMS addresses them.
ARMS = {
    "ne_h2h": ("dialog2brain_loso", "ne_hh_loso_avgsubj"),
    "ne_r2h": ("dialog2brain_loso", "s2rev_zeroshot_dialog2brain"),
    "ne_h2r": ("neuroengage_robot", "ne_hh_loso_zeroshot_ne_robot"),
    "ne_r2r": ("neuroengage_robot", "s2_ne_robot_avgsubj"),
}


def arm(name: str) -> pd.Series:
    dataset, condition = ARMS[name]
    frame = pd.read_csv(TABLES / "transfer2_subject_means.csv")
    rows = frame[(frame["dataset"] == dataset) & (frame["condition"] == condition)
                 & (frame["network"] == "all") & (frame["eval_state"] == "all")
                 & (frame["metric"] == "vertexwise_correlation")]
    if rows.empty:
        raise SystemExit(f"no rows for {name}")
    series = rows.set_index("subject")["value"].astype(float)
    return series.groupby(level=0).mean()


def report(x: np.ndarray, y: np.ndarray, label: str) -> None:
    r, p = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    print(f"    {label:28s} r {r:+.3f} (p {p:.4f})   rho {rho:+.3f} (p {p_rho:.4f})")


def main() -> None:
    motion = pd.read_csv(OUT / "facemesh_motion_per_subject.csv")
    motion = motion[motion["corpus"] == "NeuroEngage"].set_index("subject")

    for cohort, matched, mismatched, predicted in (
            ("robot", "ne_r2r", "ne_h2r", "negative"),
            ("human", "ne_h2h", "ne_r2h", "positive")):
        a, b = arm(matched), arm(mismatched)
        shared = sorted(set(a.index) & set(b.index) & set(motion.index))
        cost = np.arctanh(a.loc[shared].to_numpy()) - np.arctanh(b.loc[shared].to_numpy())
        accuracy = np.arctanh(a.loc[shared].to_numpy())

        print(f"\n{cohort} cohort  (n = {len(shared)}, mean cost {cost.mean():+.4f}, "
              f"sd {cost.std(ddof=1):.4f}, predicted {predicted})")
        for measure in MEASURES:
            values = np.log(motion.loc[shared, measure].to_numpy())
            report(values, cost, f"cost vs log {LABELS[measure]}")
        for measure in MEASURES:
            values = np.log(motion.loc[shared, measure].to_numpy())
            report(values, accuracy, f"accuracy vs log {LABELS[measure]}")

    # The cohorts can also be compared directly on the ratio of head to expression motion,
    # which is the quantity that distinguishes the two robots and does not exist for the
    # within-person gap NeuroEngage cannot supply.
    print("\nhead-to-expression ratio by cohort (NeuroEngage):")
    for condition in ("human", "robot"):
        sub = motion[motion["condition"] == condition]
        ratio = sub["rigid"] / sub["nonrigid"]
        print(f"    {condition:6s} median {ratio.median():.2f}  "
              f"mean {ratio.mean():.2f}  n {len(ratio)}")
    human = motion[motion["condition"] == "human"]
    robot = motion[motion["condition"] == "robot"]
    t, p = stats.ttest_ind(human["rigid"] / human["nonrigid"],
                           robot["rigid"] / robot["nonrigid"], equal_var=False)
    print(f"    Welch t {t:+.2f}, p {p:.4f}")


if __name__ == "__main__":
    main()
