"""Is the pooled model's gain about JOINT training, or just access to both partners?

Ricardo's point in the 2026-09-11 meeting: the fair comparison for the pooled arm is not a
volume-matched arm but an ENSEMBLE of two specialists. A human-only model and a robot-only
model, averaged, have exactly the same information available as a jointly-trained model on the
same runs -- they simply never learned jointly. So:

    ensemble on human test = mean(prediction of h2h, prediction of r2h)  vs  b2h
    ensemble on robot test = mean(prediction of r2r, prediction of h2r)  vs  b2r

If the ensemble matches the pooled model, the pooled advantage is access to both distributions.
If the pooled model wins, joint training learns something an ensemble cannot. This is better
identified than the volume-matched arm, because information is held fixed rather than run count.

No retraining: every arm already stored its per-run predictions. Targets are not stored, so they
are re-read from the brain parquet exactly as `load_runs` does (`y = read_parquet_matrix(...)`,
scored over `run.n_timepoints`). Because that reconstruction is the one risky step, the script
VALIDATES it first by re-scoring each arm's own stored predictions and checking them against the
per-run values in that arm's metrics.csv. If the reproduction drifts, the ensemble numbers are
not reported.

CPU only. Writes outputs/ensemble/{per_run,summary}.csv and summary.md.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
CLEAN = ROOT / "datasets_clean"
FT = ROOT / "TribeHRI" / "outputs" / "tribe_finetune"
INTERP = ROOT / "TribeHRI" / "outputs" / "interpretability"
OUT = Path("outputs/ensemble")
TOLERANCE = 2e-3          # per-run correlation; scoring must reproduce to this or we stop

ARMS = {                  # interpretability key -> (tribe_finetune dir, test condition)
    "paired_h2h": ("paired_h2h_marseille", "human"),
    "paired_r2h": ("paired_r2h_marseille", "human"),
    "paired_b2h": ("paired_b2h_marseille", "human"),
    "paired_h2r": ("paired_h2r_marseille", "robot"),
    "paired_r2r": ("paired_r2r_marseille", "robot"),
    "paired_b2r": ("paired_b2r_marseille", "robot"),
}
ENSEMBLES = [
    ("human", "paired_h2h", "paired_r2h", "paired_b2h"),
    ("robot", "paired_r2r", "paired_h2r", "paired_b2r"),
]


def brain_for(run_id: str) -> np.ndarray:
    """Targets, read the way load_runs reads them. conv-odd is human, conv-even robot."""
    for tree in ("marseille_human", "marseille_robot"):
        subject = run_id.split("_")[0]
        path = CLEAN / tree / subject / "brain" / f"{run_id}_brain.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
            if "time" in frame:
                frame = frame.drop(columns=["time"])
            return np.nan_to_num(frame.to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    raise SystemExit(f"no brain parquet for {run_id}")


def score(prediction: np.ndarray, target: np.ndarray) -> float:
    """The pipeline's own metric: per-vertex Pearson, then a FISHER mean over vertices.

    A plain mean over vertices is not the same statistic and is systematically low -- it
    scored every arm ~6% under its stored value, which is what the validation gate caught on
    the first run. `metrics.fisher_mean` is the aggregation `vertexwise_correlation` uses.
    """
    n = min(len(prediction), len(target))
    a = prediction[:n] - prediction[:n].mean(axis=0, keepdims=True)
    b = target[:n] - target[:n].mean(axis=0, keepdims=True)
    denominator = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(denominator > 1e-12, (a * b).sum(axis=0) / denominator, np.nan)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan")
    return float(np.tanh(np.nanmean(np.arctanh(np.clip(r, -0.999999, 0.999999)))))


def load_arm_fold(key: str, fold: int) -> dict[str, np.ndarray]:
    paths = glob.glob(str(INTERP / key / "shapley_modality" / "*" / f"fold-{fold}" /
                          "full_model_predictions.npz"))
    if not paths:
        raise SystemExit(f"no predictions for {key} fold {fold}")
    data = np.load(paths[0], allow_pickle=True)
    predictions, lengths = data["predictions"], data["run_lengths"]
    ids = [str(x) for x in data["run_ids"]]
    subjects = [str(x) for x in data["subjects"]]
    out, offset = {}, 0
    for run_id, subject, length in zip(ids, subjects, lengths):
        block = predictions[offset:offset + int(length)] if predictions.ndim == 2 else predictions[len(out)]
        offset += int(length)
        out[run_id] = (block, subject)
    return out


def stored_per_run(directory: str, fold: int) -> dict[str, float]:
    path = FT / directory / f"fold-{fold}" / "metrics.csv"
    frame = pd.read_csv(path)
    frame = frame[(frame["network"] == "all") & (frame["eval_state"] == "all")
                  & (frame["metric"] == "vertexwise_correlation")]
    return dict(zip(frame["run"].astype(str), frame["value"].astype(float)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--folds", type=int, default=5)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    targets: dict[str, np.ndarray] = {}
    rows, checks = [], []

    for fold in range(arguments.folds):
        loaded = {key: load_arm_fold(key, fold) for key in ARMS}
        stored = {key: stored_per_run(directory, fold) for key, (directory, _) in ARMS.items()}
        print(f"fold {fold}: " + ", ".join(f"{k}={len(v)}" for k, v in loaded.items()), flush=True)

        # --- validation: can we reproduce each arm's own stored per-run scores?
        for key in ARMS:
            for run_id, (prediction, _) in loaded[key].items():
                if run_id not in targets:
                    targets[run_id] = brain_for(run_id)
                mine = score(prediction, targets[run_id])
                theirs = stored[key].get(run_id)
                if theirs is not None:
                    checks.append({"arm": key, "fold": fold, "run": run_id,
                                   "recomputed": mine, "stored": theirs,
                                   "abs_diff": abs(mine - theirs)})

        # --- the ensemble
        for condition, arm_a, arm_b, pooled in ENSEMBLES:
            shared = sorted(set(loaded[arm_a]) & set(loaded[arm_b]) & set(loaded[pooled]))
            for run_id in shared:
                pred_a, subject = loaded[arm_a][run_id]
                pred_b, _ = loaded[arm_b][run_id]
                pred_pooled, _ = loaded[pooled][run_id]
                target = targets[run_id]
                rows.append({
                    "condition": condition, "fold": fold, "subject": subject, "run": run_id,
                    "matched_only": score(pred_a, target),
                    "mismatched_only": score(pred_b, target),
                    "ensemble": score((pred_a + pred_b) / 2.0, target),
                    "pooled": score(pred_pooled, target),
                })

    check = pd.DataFrame(checks)
    check.to_csv(arguments.output_dir / "validation.csv", index=False)
    worst = float(check["abs_diff"].max())
    print(f"\nVALIDATION: {len(check)} run-scores re-computed, worst |diff| = {worst:.2e}",
          flush=True)
    if worst > TOLERANCE:
        raise SystemExit(f"scoring does not reproduce the pipeline (tolerance {TOLERANCE}); "
                         "ensemble numbers withheld")

    per_run = pd.DataFrame(rows)
    per_run.to_csv(arguments.output_dir / "per_run.csv", index=False)

    # participant is the unit of replication; Fisher-average within participant
    z = lambda v: np.arctanh(np.clip(v, -0.999999, 0.999999))
    lines = ["# Ensemble of two specialists vs one jointly-trained model", "",
             f"Scoring validated against the pipeline's own per-run values "
             f"(worst |diff| = {worst:.1e} over {len(check)} run-scores).", ""]
    summary = []
    for condition, *_ in ENSEMBLES:
        block = per_run[per_run["condition"] == condition]
        per_subject = block.groupby("subject")[["matched_only", "mismatched_only",
                                                "ensemble", "pooled"]].apply(
            lambda g: pd.Series({c: np.tanh(z(g[c].to_numpy()).mean()) for c in g}))
        means = {c: float(per_subject[c].mean()) for c in per_subject}
        differences = z(per_subject["pooled"].to_numpy()) - z(per_subject["ensemble"].to_numpy())
        n = len(differences)
        from scipy import stats
        t = stats.ttest_1samp(differences, 0.0)
        summary.append({"condition": condition, "n_subjects": n, **means,
                        "pooled_minus_ensemble_dz": float(differences.mean()),
                        "t": float(t.statistic), "p": float(t.pvalue),
                        "d_z": float(differences.mean() / differences.std(ddof=1)),
                        "n_pooled_better": int((differences > 0).sum())})
        print(f"\n=== predicting {condition} (n={n} participants)")
        for name in ("matched_only", "mismatched_only", "ensemble", "pooled"):
            print(f"  {name:16s} r = {means[name]:.4f}")
        print(f"  pooled - ensemble: dz = {differences.mean():+.4f}, p = {t.pvalue:.3g}, "
              f"{int((differences > 0).sum())}/{n} participants")
    table = pd.DataFrame(summary)
    table.to_csv(arguments.output_dir / "summary.csv", index=False)
    lines += ["| predicting | matched only | mismatched only | ensemble of the two | pooled | pooled − ensemble | p |",
              "|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['condition']} | {r['matched_only']:.4f} | {r['mismatched_only']:.4f} "
                     f"| {r['ensemble']:.4f} | {r['pooled']:.4f} | "
                     f"{r['pooled_minus_ensemble_dz']:+.4f} (d_z {r['d_z']:+.2f}, "
                     f"{int(r['n_pooled_better'])}/{int(r['n_subjects'])}) | {r['p']:.3g} |")
    (arguments.output_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
