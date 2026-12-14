#!/usr/bin/env python
"""Dose-response inside NeuroEngage: does a partner who supplied more transfer better?

`code/richness_dose_response.py` asks this in Marseille, where each participant has both
partners and the predictor is their own human/robot gap. NeuroEngage is between-subject, so
there is no within-person gap -- but its partners still vary across participants, and by
about as much as the corpus's own human/robot difference (robot video temporal variance
spans 1.56x across the 19 robot participants against a 1.53x condition ratio). That spread
is the dynamic range this test needs.

For each participant we take the accuracy cost of having trained on the *other* partner,
scored on that participant's own held-out runs, and regress it on how much their own
partner actually supplied:

  robot cohort (n=19)   cost = z(r2r) - z(h2r);  a teleoperated partner who moved MORE
                        should be better predicted by a human-trained model, so the
                        predicted correlation with richness is NEGATIVE.
  human cohort (n=26)   cost = z(h2h) - z(r2h);  a human partner who moved MORE should be
                        harder to reach from a robot-trained model, so POSITIVE.

Both cohorts are held-out participants, so each person is scored by a model that never saw
them. The participant's own voice is the control channel: the manipulation does not touch
it, so it should be flat against transfer cost in both cohorts.

Caveats that travel with the result. n = 19 and n = 26, and unlike Marseille this is a
between-subject correlation, so richness is confounded with the participant: someone who
was more engaging may both draw more movement out of the operator and be easier to predict.
Treat it as convergent evidence for the within-Marseille result, not as a replication of it.

CPU only, nothing retrained.  sbatch code/ne_dose_response.sbatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
sys.path.insert(0, str(ROOT / "code"))
from paper_stats import ARMS, load, z  # noqa: E402  (same arm addressing as every other table)

BOOTSTRAP = 20000
SEED = 2026
CHANNELS = {
    "video": "partner's video",
    "text_without_tags": "conversation transcript",
    "audio_operator": "partner's voice",
    "audio_participant": "participant's voice (control)",
}
# (cohort label, condition in runs.csv, matched arm, mismatched arm, predicted sign)
COHORTS = [
    ("robot cohort", "robot", "ne_loso_r2r", "ne_loso_h2r", "negative"),
    ("human cohort", "human", "ne_loso_h2h", "ne_loso_r2h", "positive"),
]


def richness(runs: pd.DataFrame, condition: str, modality: str) -> pd.Series:
    """Per-participant temporal variance of one channel, runs averaged within participant."""
    sub = runs[(runs["corpus"] == "NeuroEngage")
               & (runs["condition"] == condition)
               & (runs["modality"] == modality)]
    return sub.groupby("subject")["temporal_variance"].mean()


def correlate(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    r, p = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    # Bootstrap over participants, as everywhere else in the paper: SEM-based intervals on a
    # correlation of 19 points would be optimistic, and the pairs are the unit of resampling.
    draws = np.empty(BOOTSTRAP)
    for i in range(BOOTSTRAP):
        idx = rng.integers(0, len(x), len(x))
        if np.std(x[idx]) < 1e-12 or np.std(y[idx]) < 1e-12:
            draws[i] = np.nan
            continue
        draws[i] = stats.pearsonr(x[idx], y[idx])[0]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"r": r, "p": p, "rho": rho, "p_rho": p_rho, "lo": lo, "hi": hi, "n": len(x)}


def main() -> None:
    runs = pd.read_csv(ROOT / "outputs" / "separability" / "runs.csv")
    rng = np.random.default_rng(SEED)
    rows = []

    for label, condition, matched_arm, mismatched_arm, predicted in COHORTS:
        matched = load(*ARMS[matched_arm])
        mismatched = load(*ARMS[mismatched_arm])
        shared = sorted(set(matched.index) & set(mismatched.index))
        cost = pd.Series(z(matched.loc[shared].to_numpy()) - z(mismatched.loc[shared].to_numpy()),
                         index=shared)

        print(f"\n{label}  ({matched_arm} - {mismatched_arm}, n = {len(cost)}, "
              f"predicted {predicted})")
        print(f"    mean cost {cost.mean():+.4f}   sd {cost.std(ddof=1):.4f}")

        for modality, name in CHANNELS.items():
            supplied = richness(runs, condition, modality)
            common = sorted(set(cost.index) & set(supplied.index))
            if len(common) < 5:
                print(f"    {name:32s} only {len(common)} participants in common -- skipped")
                continue
            # Log, as in the Marseille version: the predictor is a ratio-scaled quantity and
            # a factor of two should count the same wherever it sits on the scale.
            x = np.log(supplied.loc[common].to_numpy())
            y = cost.loc[common].to_numpy()
            out = correlate(x, y, rng)
            rows.append({"cohort": label, "channel": name, **out})
            print(f"    {name:32s} r {out['r']:+.3f} [{out['lo']:+.3f}, {out['hi']:+.3f}]  "
                  f"p {out['p']:.3f}   rho {out['rho']:+.3f} (p {out['p_rho']:.3f})  "
                  f"n {out['n']}")

    frame = pd.DataFrame(rows)
    # Holm across the four channels within a cohort -- the same family the Marseille
    # dose-response is corrected over, and the correction its p = .021 does not survive.
    for label in frame["cohort"].unique():
        mask = frame["cohort"] == label
        order = frame.loc[mask, "p"].to_numpy().argsort()
        m = int(mask.sum())
        holm = np.empty(m)
        running = 0.0
        for rank, position in enumerate(order):
            running = max(running, (m - rank) * frame.loc[mask, "p"].to_numpy()[position])
            holm[position] = min(running, 1.0)
        frame.loc[mask, "p_holm"] = holm

    out_dir = ROOT / "outputs" / "dose_response"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "ne_dose_response.csv", index=False)
    print(f"\nwrote {out_dir / 'ne_dose_response.csv'}")
    print(frame[["cohort", "channel", "r", "lo", "hi", "p", "p_holm", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()
