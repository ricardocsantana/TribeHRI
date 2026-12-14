#!/usr/bin/env python
"""Does a partner who moved more get predicted better, across participants?

`code/ne_dose_response.py` failed in NeuroEngage because the dependent variable it used --
the transfer *cost* -- is ~0.01 there with almost no variance: nothing to explain. Accuracy
itself is a different matter. It varies substantially across participants in both corpora, so
"was this participant's partner more animated, and was this participant better predicted"
is answerable where the transfer question was not.

Design points that decide whether the answer means anything:

  within cohort, never pooled.  NeuroEngage's conditions are disjoint groups, and the human
      cohort has both more partner motion and (possibly) different accuracy. A pooled
      correlation would be the condition contrast wearing a dose-response costume. Each
      cohort is therefore correlated separately, and the pooled value is reported only with
      condition partialled out, as a check rather than as the result.
  net accuracy.  Half of Marseille's raw accuracy is the block schedule (`sec:floor`), which
      has nothing to do with the partner and would dilute any relationship. Accuracy here is
      v(full) - v(empty) per participant from the arm's own coalition values, so the
      stimulus-independent part is removed. Raw is printed alongside for comparison.
  matched arms only.  Each participant is scored by the model trained on their own partner,
      held-out participants, so no one is scored by a model that saw them.

CPU only, nothing retrained.  sbatch code/flow_accuracy.sbatch
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
sys.path.insert(0, str(ROOT / "code"))
from experiment4_maps import load_arm  # noqa: E402

BOOTSTRAP = 20000
SEED = 2026
# (corpus, condition, matched LOSO arm)
CELLS = [
    ("NeuroEngage", "human", "loso_ne_h2h"),
    ("NeuroEngage", "robot", "loso_ne_r2r"),
    ("Marseille", "human", "loso_mar_h2h"),
    ("Marseille", "robot", "loso_mar_r2r"),
]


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


def main() -> None:
    flow = pd.read_csv(ROOT / "outputs" / "net_contrasts" / "optical_flow_per_subject.csv")
    rng = np.random.default_rng(SEED)
    pooled: dict[str, list] = {"corpus": [], "condition": [], "flow": [], "net": []}

    for corpus, condition, arm in CELLS:
        subjects, full, empty = load_arm(arm)
        raw = np.nanmean(full, axis=1)
        net = raw - np.nanmean(empty, axis=1)
        accuracy = pd.DataFrame({"subject": subjects, "raw": raw, "net": net}).set_index("subject")

        side = flow[(flow["corpus"] == corpus) & (flow["condition"] == condition)]
        side = side.set_index("subject")["flow"]
        shared = sorted(set(accuracy.index) & set(side.index))
        if len(shared) < 5:
            print(f"{corpus} {condition}: only {len(shared)} in common, skipped")
            continue

        x = np.log(side.loc[shared].to_numpy())
        print(f"\n{corpus}, {condition} cohort  (n = {len(shared)})")
        print(f"    partner flow: {side.loc[shared].min():.4f} to "
              f"{side.loc[shared].max():.4f}  ({side.loc[shared].max()/side.loc[shared].min():.2f}x spread)")
        for scale in ("net", "raw"):
            out = correlate(x, accuracy.loc[shared, scale].to_numpy(), rng)
            print(f"    {scale:4s} accuracy vs log partner flow:  r {out['r']:+.3f} "
                  f"[{out['lo']:+.3f}, {out['hi']:+.3f}]  p {out['p']:.4f}   "
                  f"rho {out['rho']:+.3f} (p {out['p_rho']:.4f})")
        pooled["corpus"].extend([corpus] * len(shared))
        pooled["condition"].extend([condition] * len(shared))
        pooled["flow"].extend(x)
        pooled["net"].extend(accuracy.loc[shared, "net"].to_numpy())

    frame = pd.DataFrame(pooled)
    frame.to_csv(ROOT / "outputs" / "net_contrasts" / "flow_accuracy.csv", index=False)

    print("\n" + "=" * 70)
    print("Pooled over cohorts, condition partialled out -- a CHECK, not the result:")
    print("=" * 70)
    for corpus in ("NeuroEngage", "Marseille"):
        sub = frame[frame["corpus"] == corpus]
        if sub["condition"].nunique() < 2:
            continue
        # Residualise both variables on the condition indicator, so what is left is variation
        # within cohorts rather than the difference between them.
        indicator = (sub["condition"] == "human").to_numpy(float)
        design = np.column_stack([np.ones(len(sub)), indicator])
        rx = sub["flow"].to_numpy() - design @ np.linalg.lstsq(design, sub["flow"], rcond=None)[0]
        ry = sub["net"].to_numpy() - design @ np.linalg.lstsq(design, sub["net"], rcond=None)[0]
        r, p = stats.pearsonr(rx, ry)
        naive, p_naive = stats.pearsonr(sub["flow"], sub["net"])
        print(f"  {corpus}: partial r {r:+.3f} (p {p:.4f}, n {len(sub)})   "
              f"[naive pooled r {naive:+.3f}, p {p_naive:.4f}]")


if __name__ == "__main__":
    main()
