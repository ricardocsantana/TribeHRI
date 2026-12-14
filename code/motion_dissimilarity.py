#!/usr/bin/env python
"""Is the operative variable how much the partner supplied, or how unlike the other partner
their motion is?

The supply account and the intervention disagree. Section 5.3 regresses transfer cost on the
gap in video *temporal variance* and gets r = +.459; Section 5.5 equalises amplitude per run
and the asymmetry does not weaken (106%, p = .63). Participation ratio was the obvious
reconciler and it fails -- r = -.364, wrong sign, and it drops out of the joint model
(`code/net_contrasts.py`, job 17542529).

The candidate tested here is *dissimilarity*. What the per-run RMS scalar preserves is the
relative timing and direction of the variation -- the shape of the partner's motion, not its
size. So the operative quantity may be how far the robot partner's motion distribution sits
from the human partner's, which would explain both results at once: a robot that barely moves
is thereby unlike an animated human (giving 5.3 its correlation), and a shape distance is
invariant to per-run rescaling (giving 5.5 its null).

Two scale-invariant distances, both computed on residuals that are centred per run and then
normalised to unit RMS per run, which is exactly the transform the dynamic arm applies:

  linear CKA between the two conditions' residual second-moment matrices. Invariant to
      isotropic scaling by construction; 1 - CKA is the dissimilarity.
  principal angles between the leading-k right singular subspaces. Answers "do the two
      partners move along the same directions", ignoring how far along them they go.

Both are then regressed on the same per-participant transfer cost the variance gap uses, and
entered jointly against it. The prediction is a POSITIVE correlation -- more unlike, more
costly -- and, if the account is right, variance dropping out of the joint model.

CPU only, no model fits.  sbatch code/motion_dissimilarity.sbatch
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
SUBSPACE_K = 10          # leading directions per condition; T is 120 per Marseille block
BOOTSTRAP = 20000
SEED = 2026


def unit_residual(values: np.ndarray) -> np.ndarray:
    """Centre over time and normalise to unit RMS -- the dynamic arm's transform exactly."""
    residual = values - values.mean(axis=0, keepdims=True)
    rms = float(np.sqrt((residual.astype(np.float64) ** 2).mean()))
    if rms <= 1e-12:
        raise ValueError("run carries no temporal variation")
    return residual / rms


def condition_residuals(subject: str, condition_tree: str) -> np.ndarray:
    """All of one participant's runs in one condition, stacked over time after normalising
    each run separately -- so a long run cannot dominate and amplitude cannot leak back in."""
    paths = sorted((CLEAN / condition_tree / subject / MODALITY).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"{subject}/{condition_tree}")
    return np.concatenate([unit_residual(read_matrix(p)) for p in paths], axis=0)


def linear_cka(a: np.ndarray, b: np.ndarray) -> float:
    """CKA between two sets of observations in the same feature space.

    The timepoints are not paired and the two conditions have different run counts, so this
    is computed on the feature-space second moments (D x D) rather than on Gram matrices.
    Equivalent to linear CKA and independent of how many timepoints each side contributes.
    """
    ca = (a.T @ a) / a.shape[0]
    cb = (b.T @ b) / b.shape[0]
    num = float((ca * cb).sum())
    den = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    return num / den if den > 0 else float("nan")


def subspace_similarity(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Mean cosine of the principal angles between the two leading-k row spaces."""
    qa = np.linalg.svd(a, full_matrices=False)[2][:k]      # (k, D), orthonormal rows
    qb = np.linalg.svd(b, full_matrices=False)[2][:k]
    return float(np.linalg.svd(qa @ qb.T, compute_uv=False).mean())


def correlate(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    r, p = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    draws = np.empty(BOOTSTRAP)
    for i in range(BOOTSTRAP):
        idx = rng.integers(0, len(x), len(x))
        draws[i] = (np.nan if min(np.std(x[idx]), np.std(y[idx])) < 1e-12
                    else stats.pearsonr(x[idx], y[idx])[0])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"r": r, "p": p, "rho": rho, "p_rho": p_rho, "lo": lo, "hi": hi, "n": len(x)}


def joint(y: np.ndarray, predictors: dict[str, np.ndarray]) -> None:
    names = list(predictors)
    design = np.column_stack([np.ones(len(y))] + [predictors[n] for n in names])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = len(y) - design.shape[1]
    se = np.sqrt(np.diag(np.linalg.pinv(design.T @ design)) * (resid @ resid) / dof)
    for name, b, s in zip(["intercept"] + names, beta, se):
        t = b / s
        print(f"      {name:22s} beta {b:+.4f}  t {t:+.2f}  p {2 * stats.t.sf(abs(t), dof):.4f}")
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    print(f"      R^2 {r2:.3f}")


def main() -> None:
    spec = CORPORA["Marseille"]
    cost_frame = pd.read_csv(ROOT / "outputs" / "dose_response" / "per_subject.csv")
    cost_frame = cost_frame[cost_frame["modality"] == MODALITY]
    cost = cost_frame.set_index("subject")["transfer_cost"]
    variance_gap = cost_frame.set_index("subject")["log_ratio"]

    rows = []
    for subject in sorted(cost.index):
        try:
            human = condition_residuals(subject, spec["human"])
            robot = condition_residuals(subject, spec["robot"])
        except (FileNotFoundError, ValueError) as exc:
            print(f"  {subject}: skipped ({exc})", flush=True)
            continue
        cka = linear_cka(human, robot)
        angles = subspace_similarity(human, robot, SUBSPACE_K)
        rows.append({"subject": subject, "cka_dissimilarity": 1.0 - cka,
                     "subspace_dissimilarity": 1.0 - angles,
                     "transfer_cost": float(cost[subject]),
                     "variance_gap": float(variance_gap[subject]),
                     "n_time_human": human.shape[0], "n_time_robot": robot.shape[0]})
        print(f"  {subject}  1-CKA {1-cka:.4f}   1-subspace {1-angles:.4f}   "
              f"cost {cost[subject]:+.4f}", flush=True)

    frame = pd.DataFrame(rows)
    out = ROOT / "outputs" / "net_contrasts"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "motion_dissimilarity.csv", index=False)

    rng = np.random.default_rng(SEED)
    y = frame["transfer_cost"].to_numpy()
    print(f"\nMarseille, n = {len(frame)}, transfer cost regressed on:")
    for column in ("cka_dissimilarity", "subspace_dissimilarity", "variance_gap"):
        out_stats = correlate(frame[column].to_numpy(), y, rng)
        print(f"  {column:26s} r {out_stats['r']:+.3f} "
              f"[{out_stats['lo']:+.3f}, {out_stats['hi']:+.3f}]  p {out_stats['p']:.4f}   "
              f"rho {out_stats['rho']:+.3f} (p {out_stats['p_rho']:.4f})")

    print("\n  how much the two dissimilarities are the same thing, and how much either is"
          "\n  the variance gap in disguise:")
    for a, b in (("cka_dissimilarity", "subspace_dissimilarity"),
                 ("cka_dissimilarity", "variance_gap"),
                 ("subspace_dissimilarity", "variance_gap")):
        r, p = stats.pearsonr(frame[a], frame[b])
        print(f"    {a:26s} vs {b:24s} r {r:+.3f} (p {p:.4f})")

    for distance in ("cka_dissimilarity", "subspace_dissimilarity"):
        print(f"\n  joint model: {distance} against the variance gap")
        joint(y, {distance: frame[distance].to_numpy(),
                  "variance_gap": frame["variance_gap"].to_numpy()})

    print(f"\nwrote {out / 'motion_dissimilarity.csv'}")


if __name__ == "__main__":
    main()
