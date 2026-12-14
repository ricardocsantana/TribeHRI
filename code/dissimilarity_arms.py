#!/usr/bin/env python
"""Does the dissimilarity account survive the test that distinguishes it from supply?

`code/motion_dissimilarity.py` established that a shape distance between the two partners'
normalised video residuals predicts transfer cost with the predicted sign (1-CKA, r = +.382,
Spearman p = .044) -- but that it is collinear with the variance gap (r = +.515) and neither
survives a joint model at n = 25. Marginal correlations on the untransformed arm cannot
separate the two accounts, because in that model both quantities are present.

The arms where they come apart are the ablation arms:

  dynamic-only   amplitude is equalised per run, so the model cannot see how far the partner
                 moved. If the variance gap still predicts this arm's cost, it can only be
                 doing so as a PROXY for something the model does see -- which is what the
                 dissimilarity account claims. Dissimilarity should hold up here relative to
                 the variance gap.
  static-only    the model has no motion at all. Neither motion measure should predict its
                 cost; this is the control that says the other two results are not an
                 artefact of the predictors themselves.

Each arm's cost is its own h2h - r2h in Fisher-z, per participant, from the same table the
grids are built on. Selection is by (condition, dataset): `marseille_paired_h2h` also exists
under `dual_audio_linear_fusion_random_init` and a dataset-only selector mixes the two.

CPU only.  sbatch code/dissimilarity_arms.sbatch
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
CONDITION = "full_train_dual_audio_linear_fusion"
ARMS = [("untransformed", ""), ("dynamic only", "_presid"), ("static only", "_pstatic")]
PREDICTORS = ("cka_dissimilarity", "subspace_dissimilarity", "variance_gap",
              "static_cosine", "static_euclid")


def arm_cost(frame: pd.DataFrame, suffix: str) -> pd.Series:
    """h2h - r2h per participant, in Fisher-z: the cost of robot-training on human runs."""
    cells = {}
    for cell in ("h2h", "r2h"):
        sub = frame[frame["dataset"] == f"marseille_paired_{cell}{suffix}"]
        cells[cell] = sub.set_index("subject")["value"].sort_index()
    shared = sorted(set(cells["h2h"].index) & set(cells["r2h"].index))
    return pd.Series(np.arctanh(cells["h2h"].loc[shared].to_numpy())
                     - np.arctanh(cells["r2h"].loc[shared].to_numpy()), index=shared)


def joint(y: np.ndarray, predictors: dict[str, np.ndarray]) -> None:
    names = list(predictors)
    design = np.column_stack([np.ones(len(y))] + [predictors[n] for n in names])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = len(y) - design.shape[1]
    se = np.sqrt(np.diag(np.linalg.pinv(design.T @ design)) * (resid @ resid) / dof)
    for name, b, s in zip(["intercept"] + names, beta, se):
        t = b / s
        print(f"        {name:24s} beta {b:+.4f}  t {t:+.2f}  "
              f"p {2 * stats.t.sf(abs(t), dof):.4f}")


def main() -> None:
    distances = pd.read_csv(ROOT / "outputs" / "net_contrasts" / "motion_dissimilarity.csv")
    distances = distances.set_index("subject")
    # The discriminating cell is static-vector distance against the STATIC arm's own cost:
    # if the mean carries habitual movement, that is where it has to show up.
    static = pd.read_csv(ROOT / "outputs" / "net_contrasts" / "static_vector_distance.csv")
    distances = distances.join(static.set_index("subject")[["static_cosine", "static_euclid"]])
    frame = pd.read_csv(ROOT / "outputs" / "tables" / "state2hz_ft_subject_means.csv")
    frame = frame[(frame["condition"] == CONDITION)
                  & (frame["metric"] == "vertexwise_correlation")
                  & (frame["network"] == "all") & (frame["eval_state"] == "all")]

    for label, suffix in ARMS:
        cost = arm_cost(frame, suffix)
        shared = sorted(set(cost.index) & set(distances.index))
        y = cost.loc[shared].to_numpy()
        print(f"\n{label}  (n = {len(shared)}, mean cost {y.mean():+.4f})")
        columns = {}
        for column in PREDICTORS:
            x = distances.loc[shared, column].to_numpy()
            columns[column] = x
            r, p = stats.pearsonr(x, y)
            rho, p_rho = stats.spearmanr(x, y)
            print(f"    {column:26s} r {r:+.3f} (p {p:.4f})   rho {rho:+.3f} (p {p_rho:.4f})")
        print("    joint, 1-CKA against the variance gap:")
        joint(y, {"cka_dissimilarity": columns["cka_dissimilarity"],
                  "variance_gap": columns["variance_gap"]})


if __name__ == "__main__":
    main()
