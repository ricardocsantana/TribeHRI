"""The analyses the three research questions need and that had never been run.

RQ2 asks whether the value of the other partner's data is *symmetric*. We had the four
add/substitute contrasts but never compared them to each other, which is the actual question --
and that comparison is better identified than the individual gains, because adding the other
condition doubles the training set by the same amount in both directions and substituting holds
the total fixed in both, so volume is common to the two arms of the comparison and cancels.

RQ3 asks whether what a partner supplies explains what a model learns from them. Group-level facts
pointing the same way ("the robot's video is less variable"; "the video channel contributes less")
are not that claim. Two analyses turn it into one:

  (a) across participants, does a participant's own difference in channel variability predict
      their own difference in that channel's Shapley value?
  (b) the proxy test: *within* a single condition, does per-run variability predict per-run
      accuracy? If it does, partner identity is a proxy for variability rather than a cause in
      its own right, and the result generalises past robots.

CPU only, nothing retrained. Writes outputs/rq/{symmetry,features_shapley,proxy}.csv and summary.md.
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
TABLES = ROOT / "outputs" / "tables"
FT = ROOT / "outputs" / "tribe_finetune"
INTERP = ROOT / "outputs" / "interpretability"
SEP = ROOT / "outputs" / "separability" / "runs.csv"
OUT = Path("outputs/rq")
ARCH = "full_train_dual_audio_linear_fusion"
NICE = {"text_without_tags": "transcript", "audio_operator": "partner's voice",
        "audio_participant": "own voice", "video": "partner's appearance"}
BOOT, SEED = 20000, 2026


def z(values: np.ndarray) -> np.ndarray:
    return np.arctanh(np.clip(values, -0.999999, 0.999999))


def subject_scores(dataset: str, prefix: str = "s2") -> pd.Series:
    frame = pd.read_csv(TABLES / f"{prefix}_subject_means.csv")
    rows = frame[(frame["dataset"] == dataset) & (frame["condition"] == ARCH)
                 & (frame["network"] == "all") & (frame["eval_state"] == "all")
                 & (frame["metric"] == "vertexwise_correlation")]
    return rows.set_index("subject")["value"].astype(float)


def paired(left: pd.Series, right: pd.Series) -> np.ndarray:
    shared = sorted(set(left.index) & set(right.index))
    return z(left.loc[shared].to_numpy()) - z(right.loc[shared].to_numpy())


def describe(values: np.ndarray, rng: np.random.Generator) -> dict:
    n = len(values)
    t = stats.ttest_1samp(values, 0.0)
    draws = rng.choice(values, size=(BOOT, n), replace=True).mean(axis=1)
    return {"n": n, "mean": float(values.mean()),
            "sem": float(values.std(ddof=1) / np.sqrt(n)),
            "ci_low": float(np.quantile(draws, .025)), "ci_high": float(np.quantile(draws, .975)),
            "t": float(t.statistic), "p": float(t.pvalue),
            "d_z": float(values.mean() / values.std(ddof=1)),
            "n_positive": int((values > 0).sum())}


# ---------------------------------------------------------------- RQ2: symmetry
def rq2_symmetry(rng: np.random.Generator) -> pd.DataFrame:
    arms = {k: subject_scores(f"marseille_paired_{k}") for k in
            ["h2h", "r2r", "b2h", "b2r", "m2h", "m2r"]}
    add_human = paired(arms["b2h"], arms["h2h"])      # + robot runs, predicting human
    add_robot = paired(arms["b2r"], arms["r2r"])      # + human runs, predicting robot
    sub_human = paired(arms["m2h"], arms["h2h"])      # half replaced, predicting human
    sub_robot = paired(arms["m2r"], arms["r2r"])      # half replaced, predicting robot

    rows = []
    for name, values, note in [
        ("add, predicting human", add_human, "robot runs added on top of human runs"),
        ("add, predicting robot", add_robot, "human runs added on top of robot runs"),
        ("substitute, predicting human", sub_human, "half the human runs replaced by robot runs"),
        ("substitute, predicting robot", sub_robot, "half the robot runs replaced by human runs"),
        ("SYMMETRY of the add-gain", add_robot - add_human,
         "is the other partner's data worth the same in both directions?"),
        ("SYMMETRY of the substitute-cost", sub_robot - sub_human,
         "does substitution hurt equally in both directions?"),
    ]:
        rows.append({"contrast": name, "note": note, **describe(values, rng)})
    return pd.DataFrame(rows)


# ------------------------------------------------- RQ3a: features predict attribution
def shapley_by_subject(arm: str) -> tuple[dict[str, np.ndarray], list[str]]:
    """{subject: (n_modalities,)} whole-cortex mean Shapley, plain mean over folds."""
    files = sorted(glob.glob(str(INTERP / arm / "shapley_modality" / "*" / "fold-*" /
                                 "shapley_by_subject.npz")))
    per_subject: dict[str, list[np.ndarray]] = {}
    modalities = None
    for path in files:
        data = np.load(path, allow_pickle=True)
        modalities = [str(m) for m in data["modalities"]]
        for subject, block in zip([str(s) for s in data["subjects"]], data["shapley"]):
            per_subject.setdefault(subject, []).append(np.nanmean(block, axis=1))
    return {s: np.nanmean(np.stack(v), axis=0) for s, v in per_subject.items()}, modalities


def variability_by_subject() -> pd.DataFrame:
    runs = pd.read_csv(SEP)
    runs = runs[runs["corpus"] == "Marseille"].copy()
    return (runs.groupby(["subject", "condition", "modality"])["temporal_variance"]
            .mean().reset_index())


def rq3_features(rng: np.random.Generator) -> pd.DataFrame:
    human_maps, modalities = shapley_by_subject("paired_b2h")
    robot_maps, _ = shapley_by_subject("paired_b2r")
    variability = variability_by_subject()
    wide = variability.pivot_table(index=["subject", "modality"], columns="condition",
                                   values="temporal_variance")
    rows = []
    for index, modality in enumerate(modalities):
        subjects, d_var, d_shap = [], [], []
        for subject in sorted(set(human_maps) & set(robot_maps)):
            key = (subject, modality)
            if key not in wide.index:
                continue
            entry = wide.loc[key]
            if not np.isfinite(entry.get("human", np.nan)) or not np.isfinite(entry.get("robot", np.nan)):
                continue
            subjects.append(subject)
            # log ratio: variability is a positive scale quantity, and the channels differ by
            # orders of magnitude, so a ratio is the comparable unit across them
            d_var.append(np.log(entry["human"] / entry["robot"]))
            d_shap.append(human_maps[subject][index] - robot_maps[subject][index])
        d_var, d_shap = np.asarray(d_var), np.asarray(d_shap)
        if len(d_var) < 8:
            continue
        rho, p_rho = stats.spearmanr(d_var, d_shap)
        r, p_r = stats.pearsonr(d_var, d_shap)
        rows.append({"modality": modality, "label": NICE.get(modality, modality),
                     "n_subjects": len(d_var),
                     "mean_log_var_ratio": float(d_var.mean()),
                     "mean_shapley_diff": float(d_shap.mean()),
                     "spearman_rho": float(rho), "p_spearman": float(p_rho),
                     "pearson_r": float(r), "p_pearson": float(p_r)})
    table = pd.DataFrame(rows)

    # pooled across channels: z-score within channel, then one correlation, permuting subjects
    # within channel so the null keeps each channel's own distribution
    pooled_x, pooled_y, blocks = [], [], []
    for index, modality in enumerate(modalities):
        subjects, xs, ys = [], [], []
        for subject in sorted(set(human_maps) & set(robot_maps)):
            key = (subject, modality)
            if key not in wide.index:
                continue
            entry = wide.loc[key]
            if not np.isfinite(entry.get("human", np.nan)) or not np.isfinite(entry.get("robot", np.nan)):
                continue
            xs.append(np.log(entry["human"] / entry["robot"]))
            ys.append(human_maps[subject][index] - robot_maps[subject][index])
        if len(xs) < 8:
            continue
        xs, ys = np.asarray(xs), np.asarray(ys)
        pooled_x.append((xs - xs.mean()) / (xs.std(ddof=1) or 1))
        pooled_y.append((ys - ys.mean()) / (ys.std(ddof=1) or 1))
        blocks.append(len(xs))
    x_all, y_all = np.concatenate(pooled_x), np.concatenate(pooled_y)
    observed = float(np.corrcoef(x_all, y_all)[0, 1])
    null = np.empty(5000)
    for draw in range(5000):
        shuffled = []
        start = 0
        for size in blocks:
            chunk = y_all[start:start + size].copy()
            rng.shuffle(chunk)
            shuffled.append(chunk)
            start += size
        null[draw] = np.corrcoef(x_all, np.concatenate(shuffled))[0, 1]
    table.attrs["pooled_r"] = observed
    table.attrs["pooled_p"] = float((np.abs(null) >= abs(observed)).mean())
    table.attrs["pooled_n"] = int(len(x_all))
    return table


# ------------------------------------------------------------- RQ3b: the proxy test
def per_run_scores(arm_dir: str) -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(str(FT / arm_dir / "fold-*" / "metrics.csv"))):
        frame = pd.read_csv(path)
        frame = frame[(frame["network"] == "all") & (frame["eval_state"] == "all")
                      & (frame["metric"] == "vertexwise_correlation")]
        frames.append(frame[["subject", "run", "value"]])
    return pd.concat(frames, ignore_index=True).groupby(["subject", "run"])["value"].mean().reset_index()


def rq3_proxy() -> pd.DataFrame:
    runs = pd.read_csv(SEP)
    runs = runs[(runs["corpus"] == "Marseille") & (runs["modality"] == "video")].copy()
    runs["run_id"] = [re.sub(r"_video$", "", r) for r in runs["run"]]
    variability = runs[["subject", "condition", "run_id", "temporal_variance"]]

    scores = []
    for condition, arm in (("human", "paired_b2h_marseille"), ("robot", "paired_b2r_marseille")):
        frame = per_run_scores(arm)
        frame["condition"] = condition
        scores.append(frame)
    scores = pd.concat(scores, ignore_index=True).rename(columns={"run": "run_id"})

    merged = scores.merge(variability, on=["subject", "condition", "run_id"], how="inner")
    merged["z_accuracy"] = z(merged["value"].to_numpy())
    merged["log_var"] = np.log(merged["temporal_variance"])
    # centre within participant x condition, so the slope is a purely within-cell relationship
    for column in ("z_accuracy", "log_var"):
        merged[f"{column}_c"] = merged.groupby(["subject", "condition"])[column].transform(
            lambda s: s - s.mean())

    rows = []
    for label, block in [("human runs only", merged[merged["condition"] == "human"]),
                         ("robot runs only", merged[merged["condition"] == "robot"]),
                         ("both conditions", merged)]:
        if len(block) < 20:
            continue
        slope, intercept, r, p, se = stats.linregress(block["log_var_c"], block["z_accuracy_c"])
        rows.append({"sample": label, "n_runs": int(len(block)),
                     "n_subjects": int(block["subject"].nunique()),
                     "slope": float(slope), "se": float(se), "t": float(slope / se),
                     "p": float(p), "r": float(r)})
    table = pd.DataFrame(rows)

    # how separable are the conditions by this variable at all? (collinearity check)
    human = merged.loc[merged["condition"] == "human", "log_var"]
    robot = merged.loc[merged["condition"] == "robot", "log_var"]
    table.attrs["auc"] = float(
        stats.mannwhitneyu(human, robot, alternative="two-sided").statistic
        / (len(human) * len(robot)))
    table.attrs["between_condition_d"] = float(
        (human.mean() - robot.mean()) / np.sqrt((human.var(ddof=1) + robot.var(ddof=1)) / 2))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    lines = ["# Analyses for the three research questions", ""]

    print("RQ2: symmetry of the other partner's data ...", flush=True)
    symmetry = rq2_symmetry(rng)
    symmetry.to_csv(arguments.output_dir / "symmetry.csv", index=False)
    lines += ["## RQ2 --- is the other partner's data worth the same in both directions?", "",
              "| contrast | Δz | 95% CI | t | p | d_z | n>0 |", "|---|---|---|---|---|---|---|"]
    for _, r in symmetry.iterrows():
        lines.append(f"| {r['contrast']} | {r['mean']:+.4f} | [{r['ci_low']:+.4f}, "
                     f"{r['ci_high']:+.4f}] | {r['t']:+.2f} | {r['p']:.2e} | {r['d_z']:+.2f} | "
                     f"{int(r['n_positive'])}/{int(r['n'])} |")
        print(f"  {r['contrast']:34s} {r['mean']:+.4f}  p={r['p']:.3g}  d_z={r['d_z']:+.2f}",
              flush=True)
    lines.append("")

    print("\nRQ3a: does input variability predict attribution, across participants ...", flush=True)
    features = rq3_features(rng)
    features.to_csv(arguments.output_dir / "features_shapley.csv", index=False)
    lines += ["## RQ3a --- per-participant Δvariability vs ΔShapley", "",
              "| channel | n | mean log var ratio | mean ΔShapley | Spearman ρ | p |",
              "|---|---|---|---|---|---|"]
    for _, r in features.iterrows():
        lines.append(f"| {r['label']} | {int(r['n_subjects'])} | {r['mean_log_var_ratio']:+.3f} | "
                     f"{r['mean_shapley_diff']:+.4f} | {r['spearman_rho']:+.3f} | "
                     f"{r['p_spearman']:.3f} |")
        print(f"  {r['label']:22s} rho={r['spearman_rho']:+.3f} p={r['p_spearman']:.3f} "
              f"(n={int(r['n_subjects'])})", flush=True)
    lines += ["", f"Pooled across channels (z-scored within channel): r = "
                  f"{features.attrs['pooled_r']:+.3f}, permutation p = "
                  f"{features.attrs['pooled_p']:.4f}, n = {features.attrs['pooled_n']} "
                  f"participant-channel pairs.", ""]
    print(f"  POOLED r={features.attrs['pooled_r']:+.3f} p={features.attrs['pooled_p']:.4f}",
          flush=True)

    print("\nRQ3b: the proxy test ...", flush=True)
    proxy = rq3_proxy()
    proxy.to_csv(arguments.output_dir / "proxy.csv", index=False)
    lines += ["## RQ3b --- does per-run variability predict per-run accuracy *within* condition?",
              "",
              "Accuracy and video variability are both centred within participant x condition, so "
              "every slope below is a within-cell relationship and carries no between-condition "
              "information.", "",
              "| sample | runs | slope | t | p | r |", "|---|---|---|---|---|---|"]
    for _, r in proxy.iterrows():
        lines.append(f"| {r['sample']} | {int(r['n_runs'])} | {r['slope']:+.4f} | {r['t']:+.2f} | "
                     f"{r['p']:.3f} | {r['r']:+.3f} |")
        print(f"  {r['sample']:18s} slope={r['slope']:+.4f} t={r['t']:+.2f} p={r['p']:.3g} "
              f"(n={int(r['n_runs'])} runs)", flush=True)
    lines += ["", f"Between-condition separation on the same variable: Cohen's d = "
                  f"{proxy.attrs['between_condition_d']:+.2f}, AUC = {proxy.attrs['auc']:.3f} --- "
                  f"the conditions are strongly separable by video variability, which is why the "
                  f"within-condition slope is the informative statistic rather than a model with "
                  f"condition as a covariate.", ""]
    print(f"  between-condition d={proxy.attrs['between_condition_d']:+.2f} "
          f"AUC={proxy.attrs['auc']:.3f}", flush=True)

    (arguments.output_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
