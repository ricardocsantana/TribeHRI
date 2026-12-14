"""Does a participant's own richness gap predict their own transfer cost?

The richness account currently rests on two corpora: Marseille's robot supplies 2.6x less
visual variation than its human partner and shows a transfer cost, NeuroEngage's supplies
1.5x less and shows none.  Two data points cannot distinguish "richness drives it" from any
other way the two corpora differ, and no further corpus is coming.

Marseille's within-subject design has the variance to do better.  The human confederate did
not behave identically with every participant, so the per-participant richness gap has real
spread -- the video H/R ratio runs 0.68 to 5.64 across the 25 participants, with two of them
below 1.  If richness is the mechanism, the participants whose two partners differed most
should be the participants whose models transfer worst.  That is a 25-point test inside one
corpus, and it needs no forward passes: every input is already on disk.

Three outcomes per channel:

  (a) the participant's Shapley gap for that same channel (input richness -> model use)
  (b) the participant's transfer cost, h2h - r2h  (input richness -> generalisation)
  (c) all three partner channels jointly against (b), to see whether they carry independent
      variance or one absorbs the others

POWER IS NOT EQUAL ACROSS CHANNELS AND THIS IS NOT A RESULT OF THE ANALYSIS.  Per-subject
spread of the H/R ratio: appearance sd 1.21, content sd 0.32, partner's voice sd 0.05, own
voice sd 0.05.  The partner's voice is the most CONSISTENT channel in the corpus (human
higher for 25/25 participants) precisely because it barely varies between participants --
which makes it excellent for a paired test and nearly useless for a regression.  So this
file can test appearance and content; the voice dimension has to come from the ablation.  A
flat correlation for voice here is a statement about spread, not about mechanism, and it is
reported as such.

Own voice is the negative control: unchanged between conditions (ratio 1.03, decodes at
chance), so it should predict nothing.  It is also used as a nuisance regressor, because a
participant whose recordings are simply noisier overall would show a larger gap in every
channel for a reason that has nothing to do with the partner.

CPU only, nothing retrained.  Writes outputs/dose_response/{per_subject,correlations,
joint_model}.csv plus summary.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
TABLES = ROOT / "outputs" / "tables"
MAPS = ROOT / "outputs" / "deficit_maps"
RUNS = ROOT / "outputs" / "separability" / "runs.csv"
OUT = Path("outputs/dose_response")

FT = "full_train_dual_audio_linear_fusion"
BOOTSTRAP = 20000
SEED = 2026

CHANNELS = {
    "video": "partner's appearance",
    "text_without_tags": "content (text)",
    "audio_operator": "partner's voice",
    "audio_participant": "own voice (control)",
}
PARTNER_CHANNELS = ["video", "text_without_tags", "audio_operator"]
CONTROL_CHANNEL = "audio_participant"


def z(values: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(values, -0.999999, 0.999999))


def richness_gaps(exclude_runs: set[str]) -> pd.DataFrame:
    """Per-subject human-minus-robot richness, per channel, Marseille only.

    Two parameterisations, because they answer slightly different questions and the video
    channel is skewed enough that they can disagree: the raw difference is what a linear
    model wants, the log ratio is scale-free and is what the paper quotes.  Both are
    reported; the log ratio is primary.
    """
    runs = pd.read_csv(RUNS)
    runs = runs[(runs.corpus == "Marseille") & (~runs.run.isin(exclude_runs))]
    per_subject = (runs.groupby(["modality", "condition", "subject"])["temporal_variance"]
                   .mean().reset_index())
    wide = per_subject.pivot_table(index=["modality", "subject"], columns="condition",
                                   values="temporal_variance")
    wide = wide.dropna(subset=["human", "robot"]).reset_index()
    wide["gap"] = wide["human"] - wide["robot"]
    wide["log_ratio"] = np.log(wide["human"] / wide["robot"])
    return wide


def shapley_gaps() -> pd.DataFrame:
    """Per-subject, per-channel Shapley difference between the two partner conditions.

    Averaged over `tested` vertices only -- the medial wall and any vertex the contrast
    could not evaluate are stored as zeros, and including them would shrink every
    participant's value toward zero by the same factor, which is harmless for a correlation
    but makes the magnitudes uninterpretable next to the network tables.
    """
    rows = []
    for modality in CHANNELS:
        path = MAPS / f"shapley_paired_b2h_vs_paired_b2r_all_{modality}.npz"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        with np.load(path, allow_pickle=True) as data:
            subjects = [str(s) for s in data["subjects"]]
            per_subject = data["per_subject"]
            tested = data["tested"].astype(bool)
        values = per_subject[:, tested].mean(axis=1)
        for subject, value in zip(subjects, values):
            rows.append({"modality": modality, "subject": subject, "shapley_gap": float(value)})
    return pd.DataFrame(rows)


def transfer_cost() -> pd.Series:
    """Per-subject h2h - r2h in Fisher-z: how much this participant's model loses when it
    was trained on the wrong partner.  Positive = the matched model is better."""
    frame = pd.read_csv(TABLES / "s2_subject_means.csv")
    frame = frame[(frame.network == "all") & (frame.eval_state == "all")
                  & (frame.metric == "vertexwise_correlation") & (frame.condition == FT)]
    cells = {}
    for name, dataset in (("h2h", "marseille_paired_h2h"), ("r2h", "marseille_paired_r2h")):
        rows = frame[frame.dataset == dataset]
        if rows.empty:
            raise SystemExit(f"no rows for {dataset}")
        cells[name] = rows.set_index("subject")["value"].astype(float)
    shared = sorted(set(cells["h2h"].index) & set(cells["r2h"].index))
    return pd.Series(z(cells["h2h"].loc[shared].to_numpy()) - z(cells["r2h"].loc[shared].to_numpy()),
                     index=shared, name="transfer_cost")


def correlate(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    """Pearson and Spearman with a bootstrap CI over participants.

    The bootstrap resamples participants rather than relying on the parametric interval:
    n=25 with a skewed predictor is exactly the case where the two disagree, and the
    participant is the unit of replication everywhere else in this project.
    """
    n = len(x)
    r, p = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    idx = rng.integers(0, n, size=(BOOTSTRAP, n))
    draws = np.empty(BOOTSTRAP)
    for i, take in enumerate(idx):
        xs, ys = x[take], y[take]
        if xs.std() == 0 or ys.std() == 0:
            draws[i] = np.nan
            continue
        draws[i] = np.corrcoef(xs, ys)[0, 1]
    draws = draws[np.isfinite(draws)]
    return {
        "n": n, "pearson_r": float(r), "p": float(p),
        "spearman_rho": float(rho), "p_spearman": float(p_rho),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "predictor_sd": float(x.std(ddof=1)),
        "predictor_range": f"[{x.min():.3f}, {x.max():.3f}]",
    }


def partial_out(y: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    """Residualise y on a nuisance regressor plus intercept."""
    design = np.column_stack([np.ones(len(nuisance)), nuisance])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ beta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-run", action="append", default=[],
                        help="run id to drop from the richness statistics (repeatable)")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    rich = richness_gaps(set(args.exclude_run))
    shap = shapley_gaps()
    cost = transfer_cost()

    merged = rich.merge(shap, on=["modality", "subject"], how="inner")
    merged = merged.merge(cost.rename("transfer_cost"), left_on="subject", right_index=True,
                          how="inner")
    merged["label"] = merged["modality"].map(CHANNELS)
    merged.to_csv(OUT / "per_subject.csv", index=False)
    print(f"Merged {merged.subject.nunique()} participants x {merged.modality.nunique()} channels\n")

    control = (merged[merged.modality == CONTROL_CHANNEL]
               .set_index("subject")["log_ratio"])

    results = []
    for predictor in ("log_ratio", "gap"):
        for modality in CHANNELS:
            sub = merged[merged.modality == modality].set_index("subject").sort_index()
            x = sub[predictor].to_numpy(dtype=float)
            for outcome in ("shapley_gap", "transfer_cost"):
                y = sub[outcome].to_numpy(dtype=float)
                row = {"predictor": predictor, "modality": modality,
                       "label": CHANNELS[modality], "outcome": outcome, "adjusted": False}
                row.update(correlate(x, y, rng))
                results.append(row)
                # Same correlation with the own-voice gap partialled out. A participant
                # whose recordings are noisier overall inflates every channel's gap for a
                # reason unrelated to the partner; own voice is the channel the conditions
                # hold constant, so it is the right nuisance term.
                if modality != CONTROL_CHANNEL:
                    nuisance = control.loc[sub.index].to_numpy(dtype=float)
                    adj = {"predictor": predictor, "modality": modality,
                           "label": CHANNELS[modality], "outcome": outcome, "adjusted": True}
                    adj.update(correlate(partial_out(x, nuisance), partial_out(y, nuisance), rng))
                    results.append(adj)

    frame = pd.DataFrame(results)
    frame.to_csv(OUT / "correlations.csv", index=False)

    for outcome in ("shapley_gap", "transfer_cost"):
        print(f"=== richness gap (log ratio) vs {outcome} ===")
        print(f"{'channel':26s} {'r':>7s} {'95% CI':>18s} {'p':>8s} {'rho':>7s} "
              f"{'pred sd':>8s}  adjusted r")
        for modality in CHANNELS:
            raw = frame[(frame.predictor == "log_ratio") & (frame.modality == modality)
                        & (frame.outcome == outcome) & (~frame.adjusted)].iloc[0]
            adj = frame[(frame.predictor == "log_ratio") & (frame.modality == modality)
                        & (frame.outcome == outcome) & (frame.adjusted)]
            adj_txt = "--" if adj.empty else f"{adj.iloc[0]['pearson_r']:+.3f}"
            print(f"{CHANNELS[modality]:26s} {raw['pearson_r']:+7.3f} "
                  f"[{raw['ci95_low']:+.3f},{raw['ci95_high']:+.3f}] {raw['p']:8.4f} "
                  f"{raw['spearman_rho']:+7.3f} {raw['predictor_sd']:8.3f}  {adj_txt}")
        print()

    # ---- (c) the three partner channels jointly ----
    wide = merged.pivot_table(index="subject", columns="modality", values="log_ratio")
    y = merged.groupby("subject")["transfer_cost"].first().loc[wide.index].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(wide))] +
                             [wide[m].to_numpy(dtype=float) for m in PARTNER_CHANNELS])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ beta
    resid = y - fitted
    dof = len(y) - design.shape[1]
    mse = float(resid @ resid / dof)
    cov = mse * np.linalg.pinv(design.T @ design)
    se = np.sqrt(np.diag(cov))
    r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())

    joint = []
    names = ["intercept"] + PARTNER_CHANNELS
    for name, b, s in zip(names, beta, se):
        t = b / s if s > 0 else np.nan
        joint.append({"term": name, "label": CHANNELS.get(name, name), "beta": float(b),
                      "se": float(s), "t": float(t),
                      "p": float(2 * stats.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan})
    joint_frame = pd.DataFrame(joint)
    joint_frame.attrs["r2"] = r2
    joint_frame.to_csv(OUT / "joint_model.csv", index=False)

    print(f"=== all three partner channels jointly vs transfer cost (n={len(y)}, R2={r2:.3f}) ===")
    print(f"{'term':26s} {'beta':>9s} {'se':>8s} {'t':>7s} {'p':>8s}")
    for row in joint:
        print(f"{row['label']:26s} {row['beta']:+9.4f} {row['se']:8.4f} "
              f"{row['t']:+7.2f} {row['p']:8.4f}")
    print(f"\n  n={len(y)} with 3 predictors is thin; read the sign and the joint R2, not the "
          f"individual p values.\n  The partner's voice term is uninterpretable here -- its "
          f"between-subject sd is 0.05.")


if __name__ == "__main__":
    main()
