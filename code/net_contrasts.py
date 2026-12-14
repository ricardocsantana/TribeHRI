#!/usr/bin/env python
"""Two corrections the draft needs, both computable from artifacts already on disk.

**A. Cross-corpus transfer percentages are reported on a floor-inflated denominator.**
`sec:floor` rule 3 says any unavoidable cross-corpus statement goes on v(full) - v(0).
Equation `eq:rel` obeys half of that: its numerator is a difference of two arms scored on the
same runs, so the stimulus-independent component largely cancels -- but its denominator is a
matched-model accuracy that still contains that component in full. Marseille's floor is
61-67% of held-out-participant accuracy and NeuroEngage's is ~1%, so the same percentage
means very different things in the two corpora and the cross-corpus comparison in the
abstract is deflated on one side only.

This recomputes every transfer cost on the net scale, per participant, from the LOSO
Shapley arms' own coalition values -- which is better than deflating by a corpus-level floor
share, because the floor is arm-specific: `RESULTS`/B9c reports v(0) of .1252 for Marseille
h2h against .0990 for r2h, so part of the raw contrast is a difference in the block prior the
two models learned rather than in what they learned from the conversation. Netting per arm
separates those.

**B. Section 5.3 and Section 5.5 cannot both be magnitude claims.**
5.3 regresses transfer cost on the gap in video *temporal variance* -- how far the channel
moved. 5.5 equalises amplitude per run and the asymmetry does not weaken. If distance moved
were doing the work, equalising it should have cost something. The candidate that survives
rescaling is *participation ratio*: PR is exactly invariant under X -> cX, since numerator
and denominator both pick up c^4, so RMS-equalisation cannot restore a channel confined to a
degenerate subspace. This re-runs the 5.3 regression with the PR gap as predictor alongside
the variance gap, and reports how correlated the two predictors are -- if PR carries it, 5.1,
5.3 and 5.5 become one account instead of two that contradict each other.

CPU only, nothing retrained.  sbatch code/net_contrasts.sbatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
INTERP = ROOT / "outputs" / "interpretability"
sys.path.insert(0, str(ROOT / "code"))
from experiment4_maps import load_arm  # noqa: E402  (same coalition reader, same guards)

BOOTSTRAP = 20000
SEED = 2026

# (label, corpus, matched arm dir, mismatched arm dir) -- the four columns of the LOSO grid.
COLUMNS = [
    ("Marseille, predicting human",   "Marseille",   "loso_mar_h2h", "loso_mar_r2h"),
    ("Marseille, predicting robot",   "Marseille",   "loso_mar_r2r", "loso_mar_h2r"),
    ("NeuroEngage, predicting human", "NeuroEngage", "loso_ne_h2h",  "loso_ne_r2h"),
    ("NeuroEngage, predicting robot", "NeuroEngage", "loso_ne_r2r",  "loso_ne_h2r"),
]


def cortex_mean(values: np.ndarray) -> np.ndarray:
    """Mean over vertices per participant; the medial wall is NaN in these arrays."""
    return np.nanmean(values, axis=1)


def part_a() -> pd.DataFrame:
    print("=" * 78)
    print("A. Transfer cost on the raw and the net scale")
    print("=" * 78)
    rows = []
    for label, corpus, matched_arm, mismatched_arm in COLUMNS:
        m_subj, m_full, m_empty = load_arm(matched_arm)
        x_subj, x_full, x_empty = load_arm(mismatched_arm)
        shared = sorted(set(m_subj) & set(x_subj))
        mi = [m_subj.index(s) for s in shared]
        xi = [x_subj.index(s) for s in shared]

        m_raw, m_floor = cortex_mean(m_full)[mi], cortex_mean(m_empty)[mi]
        x_raw, x_floor = cortex_mean(x_full)[xi], cortex_mean(x_empty)[xi]
        m_net, x_net = m_raw - m_floor, x_raw - x_floor

        raw_cost, net_cost = m_raw - x_raw, m_net - x_net
        raw_rel = 100.0 * raw_cost.mean() / m_raw.mean()
        net_rel = 100.0 * net_cost.mean() / m_net.mean()
        t_net, p_net = stats.ttest_rel(net_cost, np.zeros_like(net_cost))

        print(f"\n{label}  (n = {len(shared)})")
        print(f"    matched   raw z {m_raw.mean():.4f}   floor {m_floor.mean():.4f}   "
              f"net {m_net.mean():.4f}   ({100*m_floor.mean()/m_raw.mean():.0f}% floor)")
        print(f"    mismatched raw z {x_raw.mean():.4f}   floor {x_floor.mean():.4f}   "
              f"net {x_net.mean():.4f}")
        print(f"    cost  raw {raw_cost.mean():+.4f} ({raw_rel:+.1f}%)   "
              f"net {net_cost.mean():+.4f} ({net_rel:+.1f}%)   "
              f"d_z {net_cost.mean()/net_cost.std(ddof=1):+.2f}  p {p_net:.4f}")
        rows.append({"column": label, "corpus": corpus, "n": len(shared),
                     "matched_raw": m_raw.mean(), "matched_floor": m_floor.mean(),
                     "matched_net": m_net.mean(), "raw_rel": raw_rel, "net_rel": net_rel,
                     "net_cost": net_cost.mean(), "p_net": p_net})
    return pd.DataFrame(rows)


def part_b() -> pd.DataFrame:
    print("\n" + "=" * 78)
    print("B. Marseille dose-response: temporal variance against participation ratio")
    print("=" * 78)
    runs = pd.read_csv(ROOT / "outputs" / "separability" / "runs.csv")
    runs = runs[(runs["corpus"] == "Marseille") & (runs["modality"] == "video")]
    per = runs.groupby(["condition", "subject"])[["temporal_variance", "participation_ratio"]].mean()

    # per_subject.csv is long over modalities and repeats `transfer_cost` on every row of a
    # participant (verified identical across the four), so any one modality's rows give the
    # per-participant dependent variable.
    cost_frame = pd.read_csv(ROOT / "outputs" / "dose_response" / "per_subject.csv")
    cost_frame = cost_frame[cost_frame["modality"] == "video"]
    cost = cost_frame.set_index("subject")["transfer_cost"]
    assert not cost.index.duplicated().any(), "video rows are not one per participant"
    print(f"    transfer cost for n = {len(cost)} participants")

    shared = sorted(set(cost.index) & set(per.loc["human"].index) & set(per.loc["robot"].index))
    gaps = {}
    for measure in ("temporal_variance", "participation_ratio"):
        human = per.loc["human", measure].loc[shared].to_numpy()
        robot = per.loc["robot", measure].loc[shared].to_numpy()
        gaps[measure] = np.log(human / robot)
    y = cost.loc[shared].to_numpy()

    rng = np.random.default_rng(SEED)
    rows = []
    for measure, x in gaps.items():
        r, p = stats.pearsonr(x, y)
        rho, p_rho = stats.spearmanr(x, y)
        draws = np.empty(BOOTSTRAP)
        for i in range(BOOTSTRAP):
            idx = rng.integers(0, len(x), len(x))
            draws[i] = (np.nan if min(np.std(x[idx]), np.std(y[idx])) < 1e-12
                        else stats.pearsonr(x[idx], y[idx])[0])
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        print(f"\n    {measure:22s} r {r:+.3f} [{lo:+.3f}, {hi:+.3f}]  p {p:.4f}   "
              f"rho {rho:+.3f} (p {p_rho:.4f})  n {len(x)}")
        rows.append({"predictor": measure, "r": r, "lo": lo, "hi": hi, "p": p,
                     "rho": rho, "p_rho": p_rho, "n": len(x)})

    # How much the two predictors are the same thing. Temporal variance is averaged over 2816
    # dimensions, so a channel whose variation collapses into few directions drags the mean
    # down -- the variance measure is already partly a dimensionality measure.
    r_pred, p_pred = stats.pearsonr(gaps["temporal_variance"], gaps["participation_ratio"])
    print(f"\n    the two gaps correlate r = {r_pred:+.3f} (p = {p_pred:.4f})")

    # Joint model: which survives with the other in?
    design = np.column_stack([np.ones(len(y)), gaps["temporal_variance"], gaps["participation_ratio"]])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = len(y) - design.shape[1]
    se = np.sqrt(np.diag(np.linalg.pinv(design.T @ design)) * (resid @ resid) / dof)
    for name, b, s in zip(("intercept", "variance gap", "PR gap"), beta, se):
        t = b / s
        print(f"    joint  {name:14s} beta {b:+.4f}  t {t:+.2f}  "
              f"p {2 * stats.t.sf(abs(t), dof):.4f}")
    print(f"    joint  R^2 {1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean())):.3f}")
    return pd.DataFrame(rows)


def main() -> None:
    out = ROOT / "outputs" / "net_contrasts"
    out.mkdir(parents=True, exist_ok=True)
    part_a().to_csv(out / "net_transfer_costs.csv", index=False)
    part_b().to_csv(out / "dose_response_pr.csv", index=False)
    print(f"\nwrote {out}/net_transfer_costs.csv and dose_response_pr.csv")


if __name__ == "__main__":
    main()
