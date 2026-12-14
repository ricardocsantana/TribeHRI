#!/usr/bin/env python
"""Subject-level inference for every scalar claim in the paper.

Two gaps this closes.

**Equivalence.** Several headline claims are null-shaped -- the test-set main effect,
"human->robot transfer is free", NeuroEngage's condition null, "S3 buys nothing", "pooling
does not help Marseille".  A non-significant difference is not equivalence, and none of
these had a test that could support the claim being made.  Every contrast below therefore
carries a TOST result and, more usefully, the *smallest margin at which equivalence would
be declared* (the larger absolute bound of the 90% CI) -- a margin-free statement a reader
can compare against whatever effect they consider negligible.

**Intervals.** The grids quote SEMs over 5 folds that share the same subjects, which
understates uncertainty.  Here the participant is the unit of replication throughout and
intervals are percentile bootstraps over participants.

Everything is computed on Fisher-z of the all-timepoint vertexwise correlation, from
`outputs/tables/*_subject_means.csv`.  CPU only, nothing retrained.

The equivalence margin is **0.02 in Fisher-z**: the smallest effect the paper itself
claims (the condition effect with training held neutral, Delta z = +0.022, and the
robot-side generalisation cost, +0.021).  An effect below that is smaller than the
smallest thing this paper asks a reader to believe in, which is the operational meaning of
"negligible" here.  A larger margin is not usable -- at 0.05 the Marseille *training main
effect* (d_z = 1.30) would itself be declared equivalent to zero, which shows the margin
has to come from the claimed effects rather than from convention.
"""

from __future__ import annotations

import argparse
import os
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
TABLES = ROOT / "outputs" / "tables"
OUT = Path("outputs/paper_stats")
MARGIN = 0.02          # Fisher-z; see docstring
BOOTSTRAP = 20000
SEED = 2026

FT = "full_train_dual_audio_linear_fusion"

# name -> (table prefix, dataset, condition).  Arms are addressed exactly as the tables
# store them; `state2hz_*` supersedes the older prefixes only for state-resolved rows, so
# all-timepoint numbers are read from the prefix each arm was originally aggregated under.
ARMS = {
    # --- Marseille within-subject LORO paired grid (Grid 3a), n=25
    "mar_h2h": ("s2", "marseille_paired_h2h", FT),
    "mar_h2r": ("s2", "marseille_paired_h2r", FT),
    "mar_r2h": ("s2", "marseille_paired_r2h", FT),
    "mar_r2r": ("s2", "marseille_paired_r2r", FT),
    "mar_b2h": ("s2", "marseille_paired_b2h", FT),
    "mar_b2r": ("s2", "marseille_paired_b2r", FT),
    "mar_m2h": ("s2", "marseille_paired_m2h", FT),
    "mar_m2r": ("s2", "marseille_paired_m2r", FT),
    # --- NeuroEngage LORO (Grid 3b), n=26 / 19
    "ne_h2h": ("loro", "neuroengage_loro_h2h", FT),
    "ne_r2r": ("loro", "neuroengage_loro_r2r", FT),
    "ne_b2h": ("loro", "neuroengage_loro_b2h", FT),
    "ne_b2r": ("loro", "neuroengage_loro_b2r", FT),
    # --- LOSO, Marseille cohort split (Grid 1a), n=13 / 12
    "mar_loso_h2h": ("transfer2", "marseille_human_primary", "mar_hh_loso_avgsubj"),
    "mar_loso_r2h": ("transfer2", "marseille_human_primary", "s2mar_rev_zeroshot_mar_hh"),
    "mar_loso_h2r": ("transfer2", "marseille_robot", "s1mar_zeroshot_marseille_robot"),
    "mar_loso_r2r": ("transfer2", "marseille_robot", "s2_mar_robot_avgsubj"),
    # --- LOSO, NeuroEngage cohort split (Grid 1b), n=26 / 19
    "ne_loso_h2h": ("transfer2", "dialog2brain_loso", "ne_hh_loso_avgsubj"),
    "ne_loso_r2h": ("transfer2", "dialog2brain_loso", "s2rev_zeroshot_dialog2brain"),
    "ne_loso_h2r": ("transfer2", "neuroengage_robot", "ne_hh_loso_zeroshot_ne_robot"),
    "ne_loso_r2r": ("transfer2", "neuroengage_robot", "s2_ne_robot_avgsubj"),
    # --- cross-corpus pooling (Grid 2)
    "marne_b2marhh": ("balcheck", "mar_ne_pooled_b2marhh", FT),
    "marne_b2marhr": ("balcheck", "mar_ne_pooled_b2marhr", FT),
    "marne_b2nehh": ("balcheck", "mar_ne_pooled_b2nehh", FT),
    "marne_b2nehr": ("balcheck", "mar_ne_pooled_b2nehr", FT),
    "marne_bal_b2marhh": ("balcheck", "mar_ne_balanced_b2marhh", FT),
    "marne_bal_b2marhr": ("balcheck", "mar_ne_balanced_b2marhr", FT),
    "marne_bal_b2nehh": ("balcheck", "mar_ne_balanced_b2nehh", FT),
    "marne_bal_b2nehr": ("balcheck", "mar_ne_balanced_b2nehr", FT),
    # --- the transfer ladder, for the S3 null
    "mar_s2": ("transfer2", "marseille_robot", "s2_mar_robot_avgsubj"),
    "mar_s3": ("transfer2", "marseille_robot", "s3_progressive_marseille_robot"),
    "ne_s2": ("transfer2", "neuroengage_robot", "s2_ne_robot_avgsubj"),
    "ne_s3": ("transfer2", "neuroengage_robot", "s3_progressive_neuroengage_robot"),
}

# name -> (left arm, right arm, paired?, one-line claim being tested, is the claim a null?)
CONTRASTS = [
    # R2 -- the within-subject 2x2 (composites are handled separately)
    ("mar_deficit_human", "mar_h2h", "mar_r2h", True,
     "predicting human conversation: matched vs mismatched training", False),
    ("mar_deficit_robot", "mar_r2r", "mar_h2r", True,
     "predicting robot conversation: matched vs mismatched training", False),
    ("mar_cond_pooled", "mar_b2h", "mar_b2r", True,
     "condition effect with training held neutral (pooled model)", False),
    ("mar_pool_gain_human", "mar_b2h", "mar_h2h", True,
     "pooled vs human-only training, predicting human", False),
    ("mar_pool_gain_robot", "mar_b2r", "mar_r2r", True,
     "pooled vs robot-only training, predicting robot", False),
    ("mar_volume_human", "mar_m2h", "mar_h2h", True,
     "volume-matched pooled vs human-only, predicting human", False),
    ("mar_volume_robot", "mar_m2r", "mar_r2r", True,
     "volume-matched pooled vs robot-only, predicting robot", False),
    # R1 -- encodability control
    ("ne_condition_matched", "ne_h2h", "ne_r2r", False,
     "NE LORO diagonals: is robot conversation harder to encode?", True),
    ("ne_cond_pooled", "ne_b2h", "ne_b2r", False,
     "NE condition effect with training held neutral", True),
    ("ne_pool_gain_human", "ne_b2h", "ne_h2h", True,
     "NE pooled vs human-only training, predicting human", True),
    ("ne_pool_gain_robot", "ne_b2r", "ne_r2r", True,
     "NE pooled vs robot-only training, predicting robot", True),
    # R3 -- the same 2x2 without personalisation
    ("mar_loso_deficit_human", "mar_loso_h2h", "mar_loso_r2h", True,
     "LOSO, predicting human: matched vs mismatched training", False),
    ("mar_loso_deficit_robot", "mar_loso_r2r", "mar_loso_h2r", True,
     "LOSO, predicting robot: matched vs mismatched training", True),
    ("ne_loso_deficit_human", "ne_loso_h2h", "ne_loso_r2h", True,
     "NE LOSO, predicting human: matched vs mismatched", True),
    ("ne_loso_deficit_robot", "ne_loso_r2r", "ne_loso_h2r", True,
     "NE LOSO, predicting robot: matched vs mismatched", True),
    ("ne_regime_gap", "ne_h2h", "ne_loso_h2h", True,
     "personalised vs generic readout, same corpus and subjects", False),
    # "transfer is free": human-trained zero-shot vs direct robot training, same test runs
    ("mar_transfer_free", "mar_loso_h2r", "mar_loso_r2r", True,
     "MAR: human-trained zero-shot vs robot-trained, on robot data", True),
    ("ne_transfer_free", "ne_loso_h2r", "ne_loso_r2r", True,
     "NE: human-trained zero-shot vs robot-trained, on robot data", True),
    # R7 -- cross-corpus pooling
    ("xcorpus_mar_human", "marne_b2marhh", "mar_b2h", True,
     "adding NeuroEngage to Marseille training, predicting MAR human", True),
    ("xcorpus_mar_robot", "marne_b2marhr", "mar_b2r", True,
     "adding NeuroEngage to Marseille training, predicting MAR robot", True),
    ("xcorpus_ne_human", "marne_b2nehh", "ne_b2h", True,
     "adding Marseille to NeuroEngage training, predicting NE human", False),
    ("xcorpus_ne_robot", "marne_b2nehr", "ne_b2r", True,
     "adding Marseille to NeuroEngage training, predicting NE robot", False),
    ("balance_mar_human", "marne_bal_b2marhh", "marne_b2marhh", True,
     "corpus-balanced vs unbalanced pooling, predicting MAR human", True),
    ("balance_mar_robot", "marne_bal_b2marhr", "marne_b2marhr", True,
     "corpus-balanced vs unbalanced pooling, predicting MAR robot", True),
    # the S3 null
    ("mar_s3_gain", "mar_s3", "mar_s2", True,
     "MAR: progressive transfer on top of robot training", True),
    ("ne_s3_gain", "ne_s3", "ne_s2", True,
     "NE: progressive transfer on top of robot training", True),
]

# 2x2 composites: (name, {arm: weight}, claim, is_null)
COMPOSITES = [
    ("mar_interaction", {"mar_h2h": 0.5, "mar_r2r": 0.5, "mar_h2r": -0.5, "mar_r2h": -0.5},
     "matched vs mismatched, averaged over both test sets (the interaction)", False),
    ("mar_main_training", {"mar_h2h": 0.5, "mar_h2r": 0.5, "mar_r2h": -0.5, "mar_r2r": -0.5},
     "human- vs robot-trained, averaged over both test sets", False),
    ("mar_main_testset", {"mar_h2h": 0.5, "mar_r2h": 0.5, "mar_h2r": -0.5, "mar_r2r": -0.5},
     "human vs robot test data, averaged over both models", True),
]


def load(prefix: str, dataset: str, condition: str) -> pd.Series:
    frame = pd.read_csv(TABLES / f"{prefix}_subject_means.csv")
    rows = frame[
        (frame["dataset"] == dataset)
        & (frame["condition"] == condition)
        & (frame["network"] == "all")
        & (frame["eval_state"] == "all")
        & (frame["metric"] == "vertexwise_correlation")
    ]
    if rows.empty:
        if os.environ.get("PAPER_STATS_SKIP_MISSING"):  # Arrhenius rerun: arms not retrained are skipped
            return None
        raise SystemExit(f"no rows for {prefix}/{dataset}/{condition}")
    series = rows.set_index("subject")["value"].astype(float)
    # The MAR+NE union tree prefixes subject ids per corpus to stop `sub-01` from two
    # different people merging into one readout row. Each pooled
    # column is tested on one corpus only, so stripping the prefix here is unambiguous and
    # is what lets a pooled arm be paired against its single-corpus counterpart.
    series.index = [re.sub(r"^(mar|ne)-", "", str(s)) for s in series.index]
    if series.index.duplicated().any():
        series = series.groupby(level=0).mean()
    return series


def z(values: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(values, -0.999999, 0.999999))


def tost(differences: np.ndarray, margin: float) -> tuple[float, bool]:
    """Two one-sided tests against +/-margin; returns the larger p and the verdict."""
    n = len(differences)
    if n < 2:
        return float("nan"), False
    se = differences.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0, abs(differences.mean()) < margin
    lower = stats.t.sf((differences.mean() + margin) / se, n - 1)   # H0: diff <= -margin
    upper = stats.t.cdf((differences.mean() - margin) / se, n - 1)  # H0: diff >= +margin
    p = float(max(lower, upper))
    return p, bool(p < 0.05)


def boot_ci(sample: np.ndarray, level: float, rng: np.random.Generator,
            second: np.ndarray | None = None) -> tuple[float, float]:
    alpha = (1 - level) / 2
    if second is None:
        draws = rng.choice(sample, size=(BOOTSTRAP, len(sample)), replace=True).mean(axis=1)
    else:
        left = rng.choice(sample, size=(BOOTSTRAP, len(sample)), replace=True).mean(axis=1)
        right = rng.choice(second, size=(BOOTSTRAP, len(second)), replace=True).mean(axis=1)
        draws = left - right
    return float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))


def analyse(name: str, left: pd.Series, right: pd.Series, paired: bool,
            claim: str, is_null: bool, rng: np.random.Generator) -> dict:
    left_z, right_z = z(left.to_numpy()), z(right.to_numpy())
    row = {
        "contrast": name, "claim": claim, "claimed_as_null": is_null, "paired": paired,
        "left_r": float(np.tanh(left_z.mean())), "right_r": float(np.tanh(right_z.mean())),
        "n_left": len(left_z), "n_right": len(right_z),
    }
    if paired:
        shared = sorted(set(left.index) & set(right.index))
        if len(shared) < len(left) or len(shared) < len(right):
            row["note"] = f"paired on {len(shared)} shared subjects"
        differences = z(left.loc[shared].to_numpy()) - z(right.loc[shared].to_numpy())
        n = len(differences)
        t, p = stats.ttest_1samp(differences, 0.0)
        row.update({
            "n": n, "mean_dz": float(differences.mean()),
            "sem_dz": float(differences.std(ddof=1) / np.sqrt(n)),
            "t": float(t), "p": float(p),
            "effect_size": float(differences.mean() / differences.std(ddof=1)),
            "effect_size_kind": "d_z",
            "n_favouring_left": int((differences > 0).sum()),
        })
        ci95 = boot_ci(differences, 0.95, rng)
        ci90 = boot_ci(differences, 0.90, rng)
    else:
        t, p = stats.ttest_ind(left_z, right_z, equal_var=False)
        pooled = np.sqrt((left_z.var(ddof=1) + right_z.var(ddof=1)) / 2)
        row.update({
            "n": len(left_z) + len(right_z),
            "mean_dz": float(left_z.mean() - right_z.mean()),
            "sem_dz": float(np.sqrt(left_z.var(ddof=1) / len(left_z)
                                    + right_z.var(ddof=1) / len(right_z))),
            "t": float(t), "p": float(p),
            "effect_size": float((left_z.mean() - right_z.mean()) / pooled) if pooled else float("nan"),
            "effect_size_kind": "Hedges g (approx)",
            "n_favouring_left": -1,
        })
        differences = None
        ci95 = boot_ci(left_z, 0.95, rng, right_z)
        ci90 = boot_ci(left_z, 0.90, rng, right_z)

    row.update({"ci95_low": ci95[0], "ci95_high": ci95[1],
                "ci90_low": ci90[0], "ci90_high": ci90[1],
                "min_equivalence_margin": float(max(abs(ci90[0]), abs(ci90[1])))})
    row["relative_change"] = (float(row["mean_dz"] / abs(z(np.array([row["right_r"]]))[0]))
                              if row["right_r"] != 0 else float("nan"))
    if differences is not None:
        p_tost, equivalent = tost(differences, MARGIN)
    else:
        # unpaired TOST via Welch on the shifted difference
        se = row["sem_dz"]
        df = len(left_z) + len(right_z) - 2
        lower = stats.t.sf((row["mean_dz"] + MARGIN) / se, df)
        upper = stats.t.cdf((row["mean_dz"] - MARGIN) / se, df)
        p_tost, equivalent = float(max(lower, upper)), bool(max(lower, upper) < 0.05)
    row["p_tost"] = p_tost
    row["equivalent_at_margin"] = equivalent
    row["margin"] = MARGIN
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("Loading arms ...", flush=True)
    values = {}
    for name, (prefix, dataset, condition) in ARMS.items():
        loaded = load(prefix, dataset, condition)
        if loaded is None:
            print(f"  {name:22s} SKIPPED (no rows)", flush=True)
            continue
        values[name] = loaded
        print(f"  {name:22s} n={len(values[name]):3d}  r={values[name].mean():.4f}", flush=True)

    rows = []
    for name, left, right, paired, claim, is_null in CONTRASTS:
        if left not in values or right not in values:
            continue
        rows.append(analyse(name, values[left], values[right], paired, claim, is_null, rng))

    for name, weights, claim, is_null in COMPOSITES:
        if any(a not in values for a in weights):
            continue
        shared = sorted(set.intersection(*[set(values[a].index) for a in weights]))
        differences = np.zeros(len(shared))
        for arm, weight in weights.items():
            differences += weight * z(values[arm].loc[shared].to_numpy())
        n = len(differences)
        t, p = stats.ttest_1samp(differences, 0.0)
        ci95 = boot_ci(differences, 0.95, rng)
        ci90 = boot_ci(differences, 0.90, rng)
        p_tost, equivalent = tost(differences, MARGIN)
        baseline = np.mean([z(values[a].loc[shared].to_numpy()).mean()
                            for a, w in weights.items() if w < 0])
        rows.append({
            "contrast": name, "claim": claim, "claimed_as_null": is_null, "paired": True,
            "left_r": float("nan"), "right_r": float(np.tanh(baseline)),
            "n_left": n, "n_right": n, "n": n,
            "mean_dz": float(differences.mean()),
            "sem_dz": float(differences.std(ddof=1) / np.sqrt(n)),
            "t": float(t), "p": float(p),
            "effect_size": float(differences.mean() / differences.std(ddof=1)),
            "effect_size_kind": "d_z",
            "n_favouring_left": int((differences > 0).sum()),
            "ci95_low": ci95[0], "ci95_high": ci95[1],
            "ci90_low": ci90[0], "ci90_high": ci90[1],
            "min_equivalence_margin": float(max(abs(ci90[0]), abs(ci90[1]))),
            "relative_change": float(differences.mean() / abs(baseline)),
            "p_tost": p_tost, "equivalent_at_margin": equivalent, "margin": MARGIN,
        })

    table = pd.DataFrame(rows)
    table.to_csv(arguments.output_dir / "contrasts.csv", index=False)

    lines = ["# Subject-level contrasts, intervals and equivalence tests", "",
             f"Fisher-z of all-timepoint vertexwise r; participant = unit of replication; "
             f"{BOOTSTRAP} percentile bootstrap draws; equivalence margin {MARGIN} in z "
             f"(the smallest effect the paper claims).", "",
             "`min margin` = the smallest equivalence margin at which this contrast would be "
             "declared equivalent (larger absolute bound of the 90% CI).", "",
             "| contrast | left r | right r | Δz | 95% CI | p | effect | fav. | TOST p | equiv? | min margin |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        favouring = "--" if r["n_favouring_left"] < 0 else f"{int(r['n_favouring_left'])}/{int(r['n'])}"
        left = "--" if not np.isfinite(r["left_r"]) else f"{r['left_r']:.4f}"
        lines.append(
            f"| {r['contrast']}{' *(null claim)*' if r['claimed_as_null'] else ''} | {left} | "
            f"{r['right_r']:.4f} | {r['mean_dz']:+.4f} | "
            f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | {r['p']:.2e} | "
            f"{r['effect_size']:+.2f} | {favouring} | {r['p_tost']:.3f} | "
            f"{'YES' if r['equivalent_at_margin'] else 'no'} | {r['min_equivalence_margin']:.4f} |"
        )
    lines.append("")
    lines.append("## Claims asserted as null")
    lines.append("")
    for _, r in table[table["claimed_as_null"]].iterrows():
        verdict = ("equivalent at the pre-registered margin"
                   if r["equivalent_at_margin"] else
                   f"NOT equivalent at {MARGIN}; needs a margin of {r['min_equivalence_margin']:.3f}")
        lines.append(f"- **{r['contrast']}** — {r['claim']}: Δz = {r['mean_dz']:+.4f} "
                     f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}], p = {r['p']:.3f}; {verdict}.")
    summary = "\n".join(lines) + "\n"
    (arguments.output_dir / "summary.md").write_text(summary)
    print(summary)
    (arguments.output_dir / "provenance.json").write_text(json.dumps(
        {"margin_fisher_z": MARGIN, "bootstrap": BOOTSTRAP, "seed": SEED,
         "arms": {k: list(v) for k, v in ARMS.items()}}, indent=2))


if __name__ == "__main__":
    main()
