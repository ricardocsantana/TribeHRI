#!/usr/bin/env python
"""One table of input ratios and one of dose-response correlations, for the Section 5.2 figure.

Section 5.2 now carries a single figure covering four families of evidence that were
previously three paragraphs and two separate artifacts: what the encoder's own inputs supply,
what the raw video supplies (optical flow, face landmarks), what the raw partner voice supplies
(`voice_acoustics.py`), and whether any of those per-participant gaps predicts that
participant's transfer cost.

Those live in five CSVs written by five different scripts with three different conventions.
Consolidating them here rather than inside `paper_figures.py` keeps that file's rule -- it
plots, it does not compute -- and means the figure and any table quote one arithmetic.

The convention is the one `modality_separability.py` established and the draft already quotes:

  ratio    mean over subjects of the human condition / mean over subjects of the robot
           condition, NOT the mean of per-subject ratios
  count    Marseille is within-participant, so it is the number of participants whose own
           human partner exceeded their own robot partner, out of 25. NeuroEngage's conditions
           are disjoint cohorts and have no paired count, so it is the number of robot
           participants below the human median, as the draft does.
  gap      log(human / robot) per participant, Marseille only -- NeuroEngage has no
           within-participant gap to regress
  cost     h2h - r2h in Fisher-z: what this participant's model loses when it was trained on
           the wrong partner

Writes outputs/net_contrasts/inputs_{ratios,dose}.csv.  CPU only, nothing recomputed from
audio or video.  sbatch code/inputs_summary.sbatch
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
PAPER = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/tribehri_2027")
GEN = PAPER / "generated"
NET = ROOT / "outputs" / "net_contrasts"
SEP = ROOT / "outputs" / "separability"
DOSE = ROOT / "outputs" / "dose_response"

# (group, label, source file, column) for everything measured off the raw signal. The encoder
# channels come from richness.csv instead, because that artifact produced the numbers already
# in the draft and re-deriving them here would risk drifting from them.
RAW = [
    ("partner video, raw signal", "optical flow", "optical_flow_per_subject.csv", "flow"),
    ("partner video, raw signal", "landmarks: total", "facemesh_motion_per_subject.csv", "total"),
    ("partner video, raw signal", "landmarks: head", "facemesh_motion_per_subject.csv", "rigid"),
    ("partner video, raw signal", "landmarks: expression", "facemesh_motion_per_subject.csv",
     "nonrigid"),
    ("partner voice, raw signal", "F0 spread", "voice_acoustics_per_subject.csv", "f0_sd_st"),
    ("partner voice, raw signal", "F0 range", "voice_acoustics_per_subject.csv", "f0_range_st"),
    ("partner voice, raw signal", "spectral flux", "voice_acoustics_per_subject.csv",
     "spectral_flux"),
    ("partner voice, raw signal", "loudness dynamics", "voice_acoustics_per_subject.csv",
     "intensity_sd_db"),
]
# Encoder channels, in the order the draft ranks them. The transcript is deliberately absent:
# it is the one channel the robot condition makes *more* predictable, which belongs with the
# Shapley result in Section 5.3 rather than with a figure about what the partner supplies.
ENCODER = [("partner's video", "video"),
           ("partner's voice", "audio_operator"),
           ("participant's voice", "audio_participant")]


def summarise(values: pd.DataFrame, corpus: str, column: str) -> dict:
    """Ratio and count for one measure in one corpus, from subject-level values."""
    wide = values.pivot_table(index="subject", columns="condition", values=column)
    human = wide["human"].dropna() if "human" in wide else pd.Series(dtype=float)
    robot = wide["robot"].dropna() if "robot" in wide else pd.Series(dtype=float)
    if human.empty or robot.empty:
        return {}
    row = {"corpus": corpus, "human": float(human.mean()), "robot": float(robot.mean()),
           "ratio": float(human.mean() / robot.mean())}
    if corpus == "Marseille":
        both = wide.dropna(subset=["human", "robot"])
        difference = both["human"] - both["robot"]
        row |= {"n_effect": int((difference > 0).sum()), "n_total": int(len(both)),
                "paired_median_ratio": float((both["human"] / both["robot"]).median())}
    else:
        row |= {"n_effect": int((robot < human.median()).sum()), "n_total": int(len(robot)),
                "paired_median_ratio": np.nan}
    return row


def ratios() -> pd.DataFrame:
    rows = []
    richness = pd.read_csv(SEP / "richness.csv")
    runs = pd.read_csv(SEP / "runs.csv")
    for label, modality in ENCODER:
        for measure, marker in (("temporal_variance", "variance"),
                                ("participation_ratio", "participation ratio")):
            for corpus in ("Marseille", "NeuroEngage"):
                hit = richness[(richness["corpus"] == corpus)
                               & (richness["modality"] == modality)
                               & (richness["measure"] == measure)]
                if hit.empty:
                    continue
                hit = hit.iloc[0]
                sub = runs[(runs["corpus"] == corpus) & (runs["modality"] == modality)]
                per = sub.groupby(["condition", "subject"])[measure].mean().reset_index()
                counts = summarise(per, corpus, measure)
                rows.append({"group": "encoder inputs", "measure": label, "variant": marker,
                             "corpus": corpus, "human": float(hit["human"]),
                             "robot": float(hit["robot"]),
                             "ratio": float(hit["ratio_human_over_robot"]),
                             "n_effect": counts.get("n_effect"), "n_total": counts.get("n_total"),
                             "paired_median_ratio": counts.get("paired_median_ratio")})

    for group, label, filename, column in RAW:
        path = NET / filename
        if not path.exists():
            raise SystemExit(f"missing {path} -- run the job that writes it first")
        frame = pd.read_csv(path)
        if column not in frame.columns:
            raise SystemExit(f"{filename} has no column {column}")
        for corpus in ("Marseille", "NeuroEngage"):
            sub = frame[frame["corpus"] == corpus]
            if sub.empty:
                continue
            summary = summarise(sub, corpus, column)
            if summary:
                rows.append({"group": group, "measure": label, "variant": "raw", **summary})
    return pd.DataFrame(rows)


BOOTSTRAP = 20_000
SEED = 2026


def bootstrap_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap over participants, matching `richness_dose_response.py`.

    Not a Fisher-$z$ interval: $n = 25$ with a skewed predictor is exactly the case where the
    two disagree, and the participant is the unit of replication everywhere else in this
    project. Using the same method here is what lets the figure and the appendix quote one
    interval for the same correlation.
    """
    n = len(x)
    draws = np.empty(BOOTSTRAP)
    for index, take in enumerate(rng.integers(0, n, size=(BOOTSTRAP, n))):
        xs, ys = x[take], y[take]
        draws[index] = (np.corrcoef(xs, ys)[0, 1]
                        if xs.std() > 0 and ys.std() > 0 else np.nan)
    draws = draws[np.isfinite(draws)]
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def dose() -> pd.DataFrame:
    """Every predictor of Marseille transfer cost on one scale, encoder and raw signal alike."""
    per_subject = pd.read_csv(DOSE / "per_subject.csv")
    cost = per_subject.drop_duplicates("subject").set_index("subject")["transfer_cost"]
    published = pd.read_csv(DOSE / "correlations.csv")
    rng = np.random.default_rng(SEED)
    rows = []

    def add(group: str, label: str, gap: pd.Series) -> None:
        shared = sorted(set(gap.dropna().index) & set(cost.index))
        if len(shared) < 8:
            return
        x, y = gap.loc[shared].to_numpy(float), cost.loc[shared].to_numpy(float)
        r, p = stats.pearsonr(x, y)
        rho, p_rho = stats.spearmanr(x, y)
        low, high = bootstrap_ci(x, y, rng)
        rows.append({"group": group, "measure": label, "n": len(shared), "r": float(r),
                     "ci95_low": low, "ci95_high": high, "p": float(p), "rho": float(rho),
                     "p_rho": float(p_rho), "gap_sd": float(x.std(ddof=1))})

    for label, modality in ENCODER:
        # These four already exist in `correlations.csv`, which produced the numbers in the
        # draft. Recomputing them here would give the same r and a bootstrap interval differing
        # in the third decimal from the published one, for no gain; take them as they are.
        hit = published[(published["predictor"] == "log_ratio")
                        & (published["modality"] == modality)
                        & (published["outcome"] == "transfer_cost")
                        & (~published["adjusted"])]
        if hit.empty:
            sub = per_subject[per_subject["modality"] == modality].set_index("subject")
            add("encoder inputs", label, sub["log_ratio"])
            continue
        hit = hit.iloc[0]
        rows.append({"group": "encoder inputs", "measure": label, "n": int(hit["n"]),
                     "r": float(hit["pearson_r"]), "ci95_low": float(hit["ci95_low"]),
                     "ci95_high": float(hit["ci95_high"]), "p": float(hit["p"]),
                     "rho": float(hit["spearman_rho"]), "p_rho": float(hit["p_spearman"]),
                     "gap_sd": float(hit["predictor_sd"])})

    for group, label, filename, column in RAW:
        frame = pd.read_csv(NET / filename)
        sub = frame[frame["corpus"] == "Marseille"]
        wide = sub.pivot_table(index="subject", columns="condition", values=column)
        if not {"human", "robot"}.issubset(wide.columns):
            continue
        both = wide.dropna(subset=["human", "robot"])
        both = both[(both["human"] > 0) & (both["robot"] > 0)]
        add(group, label, np.log(both["human"] / both["robot"]))
    return pd.DataFrame(rows)


def latex_tables(ratio_table: pd.DataFrame, dose_table: pd.DataFrame) -> None:
    """The two appendix tables that tabulate the figure, written rather than hand-kept.

    The hand-written `tab:richness` drifted from the analyses twice (an optical-flow ratio on a
    different convention, a run count off by ten); anything the figure plots is emitted here
    instead so the appendix cannot disagree with it.
    """
    raw = ratio_table[ratio_table["variant"] == "raw"]
    lines = [
        "% Generated by code/inputs_summary.py -- do not edit.",
        "\\begin{table}[h]", "\\centering", "\\small",
        "\\caption{Raw-signal rows of Figure~\\ref{fig:inputs}: the human partner's condition "
        "mean divided by the robot partner's. The count is participants showing the effect, "
        "paired within participant for Marseille and against the human median for "
        "NeuroEngage.}",
        "\\label{tab:rawratios}",
        "\\begin{tabular}{llcclcc}", "\\toprule",
        " & & \\multicolumn{2}{c}{Marseille} & & \\multicolumn{2}{c}{NeuroEngage} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}",
        "channel & measure & ratio & count & & ratio & count \\\\", "\\midrule",
    ]
    group_label = {"partner video, raw signal": "video", "partner voice, raw signal": "voice"}
    for group in ("partner video, raw signal", "partner voice, raw signal"):
        block = raw[raw["group"] == group]
        measures = list(dict.fromkeys(block["measure"]))
        for position, measure in enumerate(measures):
            cells = []
            for corpus in ("Marseille", "NeuroEngage"):
                hit = block[(block["measure"] == measure) & (block["corpus"] == corpus)]
                if hit.empty:
                    cells += ["--", "--"]
                    continue
                hit = hit.iloc[0]
                cells += [f"${hit['ratio']:.2f}$",
                          f"${int(hit['n_effect'])}/{int(hit['n_total'])}$"]
            head = f"\\emph{{{group_label[group]}}}" if position == 0 else ""
            lines.append(f"{head} & {measure} & {cells[0]} & {cells[1]} & & "
                         f"{cells[2]} & {cells[3]} \\\\")
        if group != "partner voice, raw signal":
            lines.append("\\addlinespace")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    lines += [
        "\\begin{table}[h]", "\\centering", "\\small",
        "\\caption{Every predictor of transfer cost in Figure~\\ref{fig:inputs}, Marseille. "
        "The predictor is $\\log$ of that participant's human/robot ratio, the outcome their "
        "own $\\mathrm{h2h} - \\mathrm{r2h}$ in Fisher-$z$. Intervals are percentile "
        "bootstrap over participants; $p$ is uncorrected.}",
        "\\label{tab:dosefull}",
        "\\begin{tabular}{llccc}", "\\toprule",
        "source & predictor & $r$ & $95\\%$ CI & $p$ \\\\", "\\midrule",
    ]
    source = {"encoder inputs": "encoder", "partner video, raw signal": "raw video",
              "partner voice, raw signal": "raw voice"}
    for group in source:
        block = dose_table[dose_table["group"] == group]
        for position, (_, row) in enumerate(block.iterrows()):
            head = f"\\emph{{{source[group]}}}" if position == 0 else ""
            lines.append(f"{head} & {row['measure']} & ${row['r']:+.3f}$ & "
                         f"$[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]$ & "
                         f"${row['p']:.3f}$ \\\\")
        lines.append("\\addlinespace")
    lines = lines[:-1] + ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "inputs_tables.tex").write_text("\n".join(lines))
    print(f"\nwrote {GEN / 'inputs_tables.tex'}")


def main() -> None:
    NET.mkdir(parents=True, exist_ok=True)
    ratio_table = ratios()
    dose_table = dose()
    ratio_table.to_csv(NET / "inputs_ratios.csv", index=False)
    dose_table.to_csv(NET / "inputs_dose.csv", index=False)
    latex_tables(ratio_table, dose_table)

    print("=" * 78)
    print("INPUT RATIOS, human partner / robot partner")
    print("=" * 78)
    for group, block in ratio_table.groupby("group", sort=False):
        print(f"\n{group}")
        for _, row in block.iterrows():
            count = ("" if pd.isna(row.get("n_effect"))
                     else f"  {int(row['n_effect'])}/{int(row['n_total'])}")
            variant = "" if row["variant"] == "raw" else f" [{row['variant']}]"
            print(f"  {row['corpus']:12s} {row['measure']:22s}{variant:20s} "
                  f"{row['ratio']:6.2f}x{count}")

    print("\n" + "=" * 78)
    print("DOSE-RESPONSE, Marseille: log(human/robot) gap vs that participant's transfer cost")
    print("=" * 78)
    for group, block in dose_table.groupby("group", sort=False):
        print(f"\n{group}")
        for _, row in block.iterrows():
            print(f"  {row['measure']:22s} r {row['r']:+.3f} "
                  f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}]  p {row['p']:.3f}  "
                  f"rho {row['rho']:+.3f}  n {int(row['n'])}")
    print(f"\nwrote {NET / 'inputs_ratios.csv'} and {NET / 'inputs_dose.csv'}")


if __name__ == "__main__":
    main()
