#!/usr/bin/env python
"""Verify the E2 video-decomposition arms against their subject-level source.

D16 now rests on these three grids, and the previously quoted numbers were
never re-derived from `outputs/tables/state2hz_ft_subject_means.csv`.  Cell means read off
that file by hand give a human-side cost of 50.5% for the residual arm (matching the note)
but an interaction ratio of ~109% on the correlation scale against the note's 156% on
Fisher-z -- a gap large enough that one of the two is wrong.  This settles it before
anything goes in the draft.

Two traps this script is written around:

  * `marseille_paired_h2h` and `marseille_paired_r2r` each appear under TWO conditions --
    the real arm and `dual_audio_linear_fusion_random_init`.  Selecting by dataset alone
    silently mixes them and inverts the diagonal, so every selection here is by
    (condition, dataset).
  * The paper aggregates in Fisher-z and displays in r.  Both scales are printed for every
    quantity, because the note and the hand-check disagree on exactly that distinction.

CPU only.  sbatch code/verify_ablation.sbatch
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
CONDITION = "full_train_dual_audio_linear_fusion"
CELLS = ("h2h", "r2h", "r2r", "h2r")
# (label, dataset suffix).  "" is the untransformed model the other two are ratioed against.
ARMS = [("untransformed", ""), ("static (mean only)", "_pstatic"),
        ("residual (rescaled)", "_presid")]


def cells(frame: pd.DataFrame, suffix: str) -> dict[str, pd.Series]:
    """Per-subject accuracy for the four cells of one arm, indexed by subject."""
    out = {}
    for cell in CELLS:
        sub = frame[frame["dataset"] == f"marseille_paired_{cell}{suffix}"]
        if sub.empty:
            raise SystemExit(f"no rows for marseille_paired_{cell}{suffix}")
        out[cell] = sub.set_index("subject")["value"].sort_index()
    shared = sorted(set.intersection(*(set(s.index) for s in out.values())))
    return {cell: series.loc[shared] for cell, series in out.items()}


def paired(diff: np.ndarray) -> tuple[float, float, float]:
    """Mean, Cohen's d_z and two-tailed p for a within-participant difference."""
    t, p = stats.ttest_rel(diff, np.zeros_like(diff))
    return float(diff.mean()), float(diff.mean() / diff.std(ddof=1)), float(p)


def main() -> None:
    frame = pd.read_csv(ROOT / "outputs" / "tables" / "state2hz_ft_subject_means.csv")
    frame = frame[(frame["condition"] == CONDITION)
                  & (frame["metric"] == "vertexwise_correlation")
                  & (frame["network"] == "all")
                  & (frame["eval_state"] == "all")]

    reference = None
    for label, suffix in ARMS:
        data = cells(frame, suffix)
        n = len(next(iter(data.values())))
        z = {cell: np.arctanh(series.to_numpy()) for cell, series in data.items()}

        human_cost = z["h2h"] - z["r2h"]          # cost of robot-training, predicting human
        robot_cost = z["r2r"] - z["h2r"]          # cost of human-training, predicting robot
        interaction = human_cost - robot_cost

        print(f"\n{label}  (n = {n})")
        for cell in CELLS:
            print(f"    {cell:4s}  r {data[cell].mean():.4f}   z {z[cell].mean():.4f}")

        for name, diff, ref in [("human-side cost", human_cost, z["h2h"]),
                                ("robot-side cost", robot_cost, z["r2r"])]:
            mean, dz, p = paired(diff)
            # The draft quotes transfer costs on the r scale; both are printed so a number
            # lifted from here cannot land in the text on the wrong one.
            pct_z = 100.0 * mean / ref.mean()
            a, b = ("h2h", "r2h") if name.startswith("human") else ("r2r", "h2r")
            pct_r = 100.0 * (data[a].mean() - data[b].mean()) / data[a].mean()
            print(f"    {name}:  dz_mean {mean:+.4f}  d_z {dz:+.2f}  p {p:.2g}   "
                  f"{pct_r:+.1f}% on r   {pct_z:+.1f}% on z")

        mean, dz, p = paired(interaction)
        # The draft pairs every contrast with a participant count, so the relabelled
        # interaction needs its own rather than inheriting the one printed for `mar_interaction`.
        print(f"    interaction:     dz_mean {mean:+.4f}  d_z {dz:+.2f}  p {p:.2g}  "
              f"positive for {int((interaction > 0).sum())}/{n}")
        # What `paper_stats.py` calls `mar_interaction`: the MEAN of the two simple effects,
        # which is the main effect of matched training and is large even when they are equal.
        main_effect = 0.5 * (human_cost + robot_cost)
        m_mean, m_dz, m_p = paired(main_effect)
        print(f"    matched-vs-mismatched main effect (paper's `mar_interaction`): "
              f"{m_mean:+.4f}  d_z {m_dz:+.2f}  p {m_p:.2g}  "
              f"positive for {int((main_effect > 0).sum())}/{n}")

        if reference is None:
            reference = (mean, interaction)
        else:
            ref_mean, ref_interaction = reference
            share = 100.0 * mean / ref_mean
            # Paired against the untransformed arm: same 25 participants, same folds, so the
            # question "is this arm's interaction different from the full model's" is a
            # within-participant contrast and not a comparison of two independent estimates.
            d_mean, d_dz, d_p = paired(interaction - ref_interaction)
            print(f"    interaction is {share:.0f}% of the untransformed arm's; "
                  f"difference {d_mean:+.4f}, d_z {d_dz:+.2f}, p {d_p:.2g}")


if __name__ == "__main__":
    main()
