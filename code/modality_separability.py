"""How different are the two conditions in each *input* modality?

The brain results say the human-vs-robot difference is visual and is carried by the
`video` channel (outputs/yeo_contrasts/network_shapley.csv), while the
cross-corpus design argument says the robot's *appearance* is the one thing that does not
matter (EXECUTIVE_SUMMARY.md bottom line 2).  Neither claim can be adjudicated without
knowing how much each modality's embeddings actually differ between conditions, and in
which direction the difference runs.  That measurement did not exist; this makes it.

Three families of statistic, all on the model's own inputs (`datasets_clean/*`), all
scale-free so the four modalities are comparable despite different dimensionalities:

1. SEPARABILITY `d` -- distance between the two condition centroids divided by the RMS
   within-condition distance to its own centroid.  This is the statistic the design table
   already quotes for the audio channel ("condition means separate at 1.12 of the
   within-condition spread, against 0.36 for the participants' own voices"), so the audio
   rows here are a reproduction check on a number computed ad hoc in 2026-09.
   Marseille is within-subject, so `d` is computed per subject and averaged (unit of
   replication = participant, as everywhere else in this project).  NeuroEngage's
   conditions are disjoint cohorts, so its `d` can only be a corpus-level quantity and it
   is confounded with cohort -- a corpus-level Marseille `d` is reported beside it for the
   apples-to-apples comparison.

2. DECODABILITY -- leave-one-subject-out nearest-centroid classification of condition from
   a run's mean embedding.  Same statistic in both corpora, immune to the per-subject
   pairing difference.

3. RICHNESS -- per-condition temporal variance and participation ratio (effective
   dimensionality of the run's temporal covariance).  This tests the account that makes
   both claims above consistent: if the robot condition's video is simply *less* variable,
   then "video Shapley is larger in the human condition" means there is more visual signal
   to explain, not that appearance carries an agency effect.

Features are z-scored per dimension using both conditions pooled within the corpus, so no
handful of high-variance dimensions dominates a Euclidean distance; the raw (unscaled)
separability is reported alongside as a robustness check.

CPU only, nothing retrained.  Writes outputs/separability/{runs,separability,richness,
decodability}.csv plus summary.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
CLEAN = ROOT / "datasets_clean"
OUT = Path("outputs/separability")

MODALITIES = ["text_without_tags", "audio_operator", "audio_participant", "video"]
NICE = {
    "text_without_tags": "text",
    "audio_operator": "partner's voice",
    "audio_participant": "own voice",
    "video": "partner's appearance",
}
CORPORA = {
    "Marseille": {"human": "marseille_human", "robot": "marseille_robot", "paired": True},
    "NeuroEngage": {"human": "neuroengage_human", "robot": "neuroengage_robot", "paired": False},
}


def read_matrix(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    if "time" in frame:
        frame = frame.drop(columns=["time"])
    return np.nan_to_num(frame.to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def participation_ratio(values: np.ndarray) -> float:
    """Effective dimensionality of the temporal covariance: (sum l)^2 / sum l^2."""
    centred = values - values.mean(axis=0, keepdims=True)
    if centred.shape[0] < 2:
        return float("nan")
    # eigenvalues of the (n_time x n_time) Gram matrix == those of the covariance, cheaper
    gram = centred @ centred.T
    eig = np.linalg.eigvalsh(gram)
    eig = np.clip(eig, 0.0, None)
    total = eig.sum()
    if total <= 0:
        return float("nan")
    return float(total**2 / (eig**2).sum())


def collect(corpus: str, spec: dict) -> pd.DataFrame:
    rows = []
    for condition in ("human", "robot"):
        tree = CLEAN / spec[condition]
        for modality in MODALITIES:
            for path in sorted(tree.glob(f"sub-*/{modality}/*.parquet")):
                subject = path.parts[-3]
                values = read_matrix(path)
                rows.append(
                    {
                        "corpus": corpus,
                        "condition": condition,
                        "modality": modality,
                        "subject": subject,
                        "run": path.stem,
                        "n_time": values.shape[0],
                        "n_dim": values.shape[1],
                        # richness, computed before any z-scoring so it stays a property
                        # of the embedding rather than of the normalisation
                        "temporal_variance": float(values.var(axis=0).mean()),
                        "participation_ratio": participation_ratio(values),
                        "mean_vector": values.mean(axis=0),
                    }
                )
            print(f"  {corpus:12s} {condition:6s} {modality:20s} "
                  f"{sum(1 for r in rows if r['condition'] == condition and r['modality'] == modality):4d} runs",
                  flush=True)
    return pd.DataFrame(rows)


def _separability(human: np.ndarray, robot: np.ndarray) -> float:
    """||mu_H - mu_R|| / RMS within-condition distance to own centroid."""
    if len(human) < 2 or len(robot) < 2:
        return float("nan")
    mu_h, mu_r = human.mean(axis=0), robot.mean(axis=0)
    within = np.concatenate(
        [((human - mu_h) ** 2).sum(axis=1), ((robot - mu_r) ** 2).sum(axis=1)]
    )
    spread = np.sqrt(within.mean())
    if spread <= 0:
        return float("nan")
    return float(np.linalg.norm(mu_h - mu_r) / spread)


def _loso_nearest_centroid(frame: pd.DataFrame, matrix: np.ndarray) -> tuple[float, float]:
    """Leave-one-subject-out nearest-centroid accuracy, and the chance level for it."""
    labels = (frame["condition"].to_numpy() == "human").astype(int)
    subjects = frame["subject"].to_numpy()
    correct, total = 0, 0
    for held in np.unique(subjects):
        train = subjects != held
        if len(np.unique(labels[train])) < 2:
            continue
        centroids = np.stack([matrix[train][labels[train] == k].mean(axis=0) for k in (0, 1)])
        test = matrix[~train]
        distances = np.stack([((test - c) ** 2).sum(axis=1) for c in centroids])
        predicted = distances.argmin(axis=0)
        correct += int((predicted == labels[~train]).sum())
        total += int((~train).sum())
    if total == 0:
        return float("nan"), float("nan")
    majority = max(labels.mean(), 1 - labels.mean())
    return correct / total, float(majority)


def analyse(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sep_rows, rich_rows, dec_rows = [], [], []
    for corpus, spec in CORPORA.items():
        for modality in MODALITIES:
            block = runs[(runs["corpus"] == corpus) & (runs["modality"] == modality)]
            if block.empty:
                continue
            raw = np.stack(block["mean_vector"].to_numpy())
            # z-score per dimension with both conditions pooled within the corpus
            centre, scale = raw.mean(axis=0), raw.std(axis=0)
            scale = np.where(scale > 0, scale, 1.0)
            matrix = (raw - centre) / scale

            human_mask = (block["condition"] == "human").to_numpy()
            corpus_d = _separability(matrix[human_mask], matrix[~human_mask])
            corpus_d_raw = _separability(raw[human_mask], raw[~human_mask])

            # between-subject spread within a condition, as a scale reference: how big is
            # the condition shift next to the difference between two people?
            per_subject = []
            for condition, mask in (("human", human_mask), ("robot", ~human_mask)):
                sub = block[mask]
                if sub.empty:
                    continue
                means = np.stack(
                    [matrix[mask][(sub["subject"] == s).to_numpy()].mean(axis=0)
                     for s in sub["subject"].unique()]
                )
                if len(means) > 1:
                    grand = means.mean(axis=0)
                    per_subject.append(np.sqrt((((means - grand) ** 2).sum(axis=1)).mean()))
            between_subject = float(np.mean(per_subject)) if per_subject else float("nan")

            subject_d = []
            if spec["paired"]:
                for subject in sorted(block["subject"].unique()):
                    mine = (block["subject"] == subject).to_numpy()
                    h = matrix[mine & human_mask]
                    r = matrix[mine & ~human_mask]
                    value = _separability(h, r)
                    if np.isfinite(value):
                        subject_d.append(value)

            accuracy, chance = _loso_nearest_centroid(block, matrix)

            sep_rows.append(
                {
                    "corpus": corpus,
                    "modality": modality,
                    "label": NICE[modality],
                    "n_runs_human": int(human_mask.sum()),
                    "n_runs_robot": int((~human_mask).sum()),
                    "n_dim": int(block["n_dim"].iloc[0]),
                    "d_corpus": corpus_d,
                    "d_corpus_raw_units": corpus_d_raw,
                    "d_subject_mean": float(np.mean(subject_d)) if subject_d else float("nan"),
                    "d_subject_sem": (float(np.std(subject_d, ddof=1) / np.sqrt(len(subject_d)))
                                      if len(subject_d) > 1 else float("nan")),
                    "n_subjects_paired": len(subject_d),
                    "between_subject_spread": between_subject,
                }
            )
            dec_rows.append(
                {
                    "corpus": corpus,
                    "modality": modality,
                    "label": NICE[modality],
                    "loso_nearest_centroid_accuracy": accuracy,
                    "majority_baseline": chance,
                }
            )

            for column in ("temporal_variance", "participation_ratio"):
                human_values = block.loc[block["condition"] == "human", ["subject", column]]
                robot_values = block.loc[block["condition"] == "robot", ["subject", column]]
                hs = human_values.groupby("subject")[column].mean()
                rs = robot_values.groupby("subject")[column].mean()
                row = {
                    "corpus": corpus,
                    "modality": modality,
                    "label": NICE[modality],
                    "measure": column,
                    "human": float(hs.mean()),
                    "robot": float(rs.mean()),
                    "ratio_human_over_robot": float(hs.mean() / rs.mean()) if rs.mean() else float("nan"),
                }
                if spec["paired"]:
                    shared = sorted(set(hs.index) & set(rs.index))
                    difference = hs.loc[shared].to_numpy() - rs.loc[shared].to_numpy()
                    row["n_paired"] = len(shared)
                    row["paired_mean_difference"] = float(difference.mean())
                    row["paired_t"] = float(
                        difference.mean() / (difference.std(ddof=1) / np.sqrt(len(difference)))
                    ) if len(difference) > 1 and difference.std(ddof=1) > 0 else float("nan")
                    row["subjects_human_higher"] = int((difference > 0).sum())
                rich_rows.append(row)

    return pd.DataFrame(sep_rows), pd.DataFrame(rich_rows), pd.DataFrame(dec_rows)


def write_summary(sep: pd.DataFrame, rich: pd.DataFrame, dec: pd.DataFrame) -> str:
    lines = ["# Condition separability of the model's inputs", ""]
    lines.append("`d` = distance between condition centroids / RMS within-condition spread, "
                 "on per-dimension z-scored run-mean embeddings.")
    lines.append("")
    for corpus in CORPORA:
        block = sep[sep["corpus"] == corpus]
        if block.empty:
            continue
        lines.append(f"## {corpus}")
        lines.append("")
        lines.append("| modality | dim | runs H/R | d (corpus) | d (per subject) | "
                     "between-subject spread | LOSO decoding | chance |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for _, row in block.sort_values("d_corpus", ascending=False).iterrows():
            d_sub = ("--" if not np.isfinite(row["d_subject_mean"])
                     else f"{row['d_subject_mean']:.3f} ± {row['d_subject_sem']:.3f} (n={row['n_subjects_paired']})")
            accuracy = dec[(dec["corpus"] == corpus) & (dec["modality"] == row["modality"])]
            lines.append(
                f"| {row['label']} | {row['n_dim']} | {row['n_runs_human']}/{row['n_runs_robot']} | "
                f"{row['d_corpus']:.3f} | {d_sub} | {row['between_subject_spread']:.3f} | "
                f"{accuracy['loso_nearest_centroid_accuracy'].iloc[0]:.3f} | "
                f"{accuracy['majority_baseline'].iloc[0]:.3f} |"
            )
        lines.append("")
    lines.append("## Richness (is there simply less to explain in one condition?)")
    lines.append("")
    lines.append("| corpus | modality | measure | human | robot | H/R | paired t | H higher |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, row in rich.iterrows():
        paired = (f"{row.get('paired_t', float('nan')):.2f}" if np.isfinite(row.get("paired_t", float("nan"))) else "--")
        higher = (f"{int(row['subjects_human_higher'])}/{int(row['n_paired'])}"
                  if np.isfinite(row.get("n_paired", float("nan"))) else "--")
        lines.append(
            f"| {row['corpus']} | {row['label']} | {row['measure']} | {row['human']:.4g} | "
            f"{row['robot']:.4g} | {row['ratio_human_over_robot']:.3f} | {paired} | {higher} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    print("Collecting run-level embeddings ...", flush=True)
    runs = collect_all()
    runs.drop(columns=["mean_vector"]).to_csv(arguments.output_dir / "runs.csv", index=False)

    print("Analysing ...", flush=True)
    sep, rich, dec = analyse(runs)
    sep.to_csv(arguments.output_dir / "separability.csv", index=False)
    rich.to_csv(arguments.output_dir / "richness.csv", index=False)
    dec.to_csv(arguments.output_dir / "decodability.csv", index=False)
    summary = write_summary(sep, rich, dec)
    (arguments.output_dir / "summary.md").write_text(summary)
    print(summary)
    (arguments.output_dir / "provenance.json").write_text(
        json.dumps({"n_runs": int(len(runs)), "modalities": MODALITIES,
                    "corpora": {k: v for k, v in CORPORA.items()}}, indent=2)
    )


def collect_all() -> pd.DataFrame:
    frames = [collect(corpus, spec) for corpus, spec in CORPORA.items()]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    main()
