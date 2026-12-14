#!/usr/bin/env python
"""Test 1: is the dose-response predictor riding on habitual movement, or on the session?

`code/dissimilarity_arms.py` found that the video variance gap predicts the STATIC-only arm's
transfer cost (r = +.330) about as well as the untransformed arm's (+.459), although that
model's video input has zero temporal variance. Two readings survive that, and they are
distinguishable:

  (a) habitual movement survives in the mean. The video encoder consumes 4 s clips, so the
      temporal mean of its embeddings is not a still frame -- a partner who gestures
      throughout has a different mean than one who sits still. If so, the distance between a
      participant's two static vectors should be strongly correlated with their variance gap.
  (b) a session confound. The constant also holds lighting, framing and clothing. If so, the
      static-vector distance should predict transfer cost while being roughly UNcorrelated
      with the variance gap -- two different things both tracking the recording.

So the diagnostic is the correlation between the two predictors, read together with whether
the static distance predicts cost at all.

Distances are cosine (scale-free) and Euclidean between the two conditions' mean embeddings,
each averaged over that participant's runs in that condition.

CPU only.  sbatch code/static_vector_distance.sbatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
sys.path.insert(0, str(ROOT / "code"))
from modality_separability import CLEAN, CORPORA, read_matrix  # noqa: E402

MODALITY = "video"


def condition_mean(subject: str, tree: str) -> np.ndarray:
    """One vector per participant per condition: each run's temporal mean, then averaged."""
    paths = sorted((CLEAN / tree / subject / MODALITY).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"{subject}/{tree}")
    return np.mean([read_matrix(p).mean(axis=0) for p in paths], axis=0)


def main() -> None:
    spec = CORPORA["Marseille"]
    cost_frame = pd.read_csv(ROOT / "outputs" / "dose_response" / "per_subject.csv")
    cost_frame = cost_frame[cost_frame["modality"] == MODALITY].set_index("subject")
    shape = pd.read_csv(ROOT / "outputs" / "net_contrasts" / "motion_dissimilarity.csv")
    shape = shape.set_index("subject")

    rows = []
    for subject in sorted(cost_frame.index):
        human = condition_mean(subject, spec["human"])
        robot = condition_mean(subject, spec["robot"])
        cosine = 1.0 - float(human @ robot / (np.linalg.norm(human) * np.linalg.norm(robot)))
        # Normalised by the average magnitude, so it is a relative separation rather than a
        # quantity that grows with whatever scale the extractor happens to emit.
        euclid = float(np.linalg.norm(human - robot)
                       / (0.5 * (np.linalg.norm(human) + np.linalg.norm(robot))))
        rows.append({"subject": subject, "static_cosine": cosine, "static_euclid": euclid,
                     "transfer_cost": float(cost_frame.loc[subject, "transfer_cost"]),
                     "variance_gap": float(cost_frame.loc[subject, "log_ratio"]),
                     "cka_dissimilarity": float(shape.loc[subject, "cka_dissimilarity"])})
        print(f"  {subject}  cos {cosine:.4f}  euc {euclid:.4f}", flush=True)

    frame = pd.DataFrame(rows)
    out = ROOT / "outputs" / "net_contrasts" / "static_vector_distance.csv"
    frame.to_csv(out, index=False)

    y = frame["transfer_cost"].to_numpy()
    print(f"\nMarseille, n = {len(frame)}")
    print("  transfer cost regressed on:")
    for column in ("static_cosine", "static_euclid", "variance_gap", "cka_dissimilarity"):
        r, p = stats.pearsonr(frame[column], y)
        rho, p_rho = stats.spearmanr(frame[column], y)
        print(f"    {column:22s} r {r:+.3f} (p {p:.4f})   rho {rho:+.3f} (p {p_rho:.4f})")

    print("\n  THE DIAGNOSTIC -- static-vector distance against the variance gap:")
    for column in ("static_cosine", "static_euclid"):
        r, p = stats.pearsonr(frame[column], frame["variance_gap"])
        print(f"    {column:22s} vs variance_gap   r {r:+.3f} (p {p:.4f})")
        print("      -> strong: movement survives in the mean.  "
              "near zero: the two track the recording separately.")
    frame.to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
