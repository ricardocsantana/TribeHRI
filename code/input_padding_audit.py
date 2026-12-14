"""Sweep every input run in both corpora for export defects.

`sub-46_run-01` was found by accident, while chasing why NeuroEngage's video richness ratio
inverted.  Its four input parquets are roughly half real signal and half constant padding,
declared at the corpus-uniform `n_time` and paired against a full-length BOLD run -- so half
that run's brain data was trained and scored against nothing.  Two participants have now been
damaged by input-export defects (sub-44 corrupted video, sub-46 padded half-run) and both were
caught by hand.  This makes the check standing.

Three independent detectors, because each one misses a different failure:

1. TRAILING CONSTANT ROWS -- the direct measurement.  Walk backwards from the last row and
   count how many are identical to their predecessor.  A padded export has a long tail of
   exact repeats; a real recording has essentially none.  This is the only detector that
   names the true length, which is what the repair needs.

2. BYTE SIZE against the same subject's other runs of the same modality.  Constant rows
   compress to almost nothing, so a padded file is dramatically smaller than its siblings
   even though it declares the same row count.  This is what made sub-46 visible
   (8.81 MB against 19.61 MB) and it needs no parquet read, so it also catches files that
   fail to parse.

3. DEGENERATE TEMPORAL COVARIANCE -- participation ratio < 1.1.  A step from real data to a
   constant block is rank-1, so the effective dimensionality of the temporal covariance
   collapses to 1.  sub-46's video scored 1.0019.  This catches padding inserted in the
   MIDDLE of a run, which detectors 1 and 2 can both miss.

Detector 1 is authoritative, 2 and 3 are the cheap nets.  A run is reported if ANY fires,
and the report says which -- a run flagged by 2 alone is usually benign compression
variation, a run flagged by 1 or 3 is not.

CPU only, reads `datasets_clean/*` and nothing else.  Writes
outputs/separability/input_audit.csv and prints a summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
CLEAN = ROOT / "datasets_clean"
OUT = Path("outputs/separability")

MODALITIES = ["text_without_tags", "audio_operator", "audio_participant", "video"]

# Same trees modality_separability.py reads, so a defect found here is a defect in the
# numbers that file produces.
CORPORA = {
    "Marseille": {"human": "marseille_human", "robot": "marseille_robot"},
    "NeuroEngage": {"human": "neuroengage_human", "robot": "neuroengage_robot"},
}

# The tail detector cannot use a fixed threshold. A transcript embedding legitimately repeats
# whenever nobody is speaking, so text runs carry a real trailing tail -- the first version of
# this check flagged 54 runs, 52 of them text, none of them defective. The signal is not "has
# a tail" but "has a tail unlike its own modality's", so each run is scored against the
# distribution of tail fractions for the same modality in the same corpus, using median and
# MAD rather than mean and sd because the thing being detected would inflate the sd it was
# being measured against.
TAIL_MAD_MULTIPLIER = 6.0
TAIL_FRACTION_FLOOR = 0.15  # below this, never flag however unusual -- 18 rows of a 120-row run
SIZE_TOLERANCE = 0.20       # departure from the subject's median sibling size
PR_FLOOR = 1.1              # participation ratio below this is effectively rank-1


def read_matrix(path: Path) -> np.ndarray:
    frame = pd.read_parquet(path)
    if "time" in frame.columns:
        frame = frame.drop(columns=["time"])
    return np.nan_to_num(frame.to_numpy(dtype=np.float32))


def trailing_constant_rows(values: np.ndarray) -> int:
    """How many rows at the end repeat their predecessor exactly.

    Exact equality rather than a tolerance: padding is a copied or zeroed row, not a
    numerically close one, and a tolerance here would flag genuinely quiet passages in the
    audio channels.
    """
    if len(values) < 2:
        return 0
    same = np.all(values[1:] == values[:-1], axis=1)
    count = 0
    for flag in same[::-1]:
        if not flag:
            break
        count += 1
    return count


def participation_ratio(values: np.ndarray) -> float:
    """Effective dimensionality of the temporal covariance.

    Same estimator as modality_separability.py -- the T x T Gram matrix rather than the
    D x D covariance, which is cheaper and has the same non-zero eigenvalues.
    """
    if len(values) < 2:
        return float("nan")
    centred = values - values.mean(axis=0)
    gram = centred @ centred.T
    eig = np.clip(np.linalg.eigvalsh(gram), 0.0, None)
    total = eig.sum()
    if total <= 0:
        return float("nan")
    return float(total**2 / (eig**2).sum())


def audit(fast: bool) -> pd.DataFrame:
    rows = []
    for corpus, conditions in CORPORA.items():
        for condition, tree in conditions.items():
            base = CLEAN / tree
            if not base.exists():
                print(f"  ! missing tree {base}")
                continue
            for subject_dir in sorted(base.glob("sub-*")):
                for modality in MODALITIES:
                    paths = sorted((subject_dir / modality).glob("*.parquet"))
                    if not paths:
                        continue
                    # Resolve symlinks before stat: the clean trees are one-hop links and
                    # stat on the link would report the link's own size.
                    sizes = {p: p.resolve().stat().st_size for p in paths}
                    median_size = float(np.median(list(sizes.values())))
                    for path in paths:
                        record = {
                            "corpus": corpus,
                            "condition": condition,
                            "subject": subject_dir.name,
                            "modality": modality,
                            "run": path.stem,
                            # The filename carries its own modality suffix, so strip it to
                            # get an id that is comparable across the four channels -- that
                            # is what lets a short session be told from one bad channel.
                            "run_id": path.stem[: -(len(modality) + 1)],
                            "bytes": sizes[path],
                            "size_ratio": sizes[path] / median_size if median_size else np.nan,
                            "n_runs_for_subject": len(paths),
                        }
                        size_flag = abs(record["size_ratio"] - 1.0) > SIZE_TOLERANCE
                        record["flag_size"] = bool(size_flag)
                        if fast and not size_flag:
                            # Cheap pass: only open files the size detector already
                            # suspects.  Misses mid-run padding, so it is not the default.
                            record.update(n_time=np.nan, trailing_constant=np.nan,
                                          real_rows=np.nan, participation_ratio=np.nan,
                                          tail_fraction=np.nan, flag_rank=False)
                            rows.append(record)
                            continue
                        values = read_matrix(path)
                        tail = trailing_constant_rows(values)
                        pratio = participation_ratio(values)
                        record.update(
                            n_time=len(values),
                            trailing_constant=tail,
                            real_rows=len(values) - tail,
                            participation_ratio=pratio,
                            tail_fraction=tail / len(values) if len(values) else np.nan,
                            flag_rank=bool(np.isfinite(pratio) and pratio < PR_FLOOR),
                        )
                        rows.append(record)
    frame = pd.DataFrame(rows)
    frame["flag_tail"] = tail_outliers(frame)
    frame["flagged"] = frame[["flag_size", "flag_tail", "flag_rank"]].any(axis=1)
    return frame


def tail_outliers(frame: pd.DataFrame) -> pd.Series:
    """Flag runs whose trailing-constant fraction is unlike their own modality's.

    Scored within corpus x modality, so text's baseline silence does not drown out the
    detector and a video channel that should have no tail at all is held to that standard.
    """
    flags = pd.Series(False, index=frame.index)
    if "tail_fraction" not in frame:
        return flags
    for _, group in frame.groupby(["corpus", "modality"], dropna=False):
        fractions = group["tail_fraction"].to_numpy(dtype=float)
        finite = np.isfinite(fractions)
        if finite.sum() < 4:
            continue
        median = float(np.median(fractions[finite]))
        mad = float(np.median(np.abs(fractions[finite] - median)))
        # An all-identical modality (mad == 0) would make every nonzero tail infinitely
        # unusual, so fall back to the absolute floor alone in that case.
        threshold = max(median + TAIL_MAD_MULTIPLIER * mad, TAIL_FRACTION_FLOOR)
        flags.loc[group.index] = group["tail_fraction"] > threshold
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true",
                        help="only open files the byte-size detector flags (misses mid-run padding)")
    args = parser.parse_args()

    frame = audit(args.fast)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "input_audit.csv", index=False)

    total = len(frame)
    flagged = frame[frame["flagged"]]
    print(f"\nAudited {total} run-modality files across both corpora.")
    print(f"Flagged: {len(flagged)}\n")
    if flagged.empty:
        print("  no defects found")
        return

    detectors = ["flag_tail", "flag_rank", "flag_size"]
    print("  by detector: " + ", ".join(f"{d.replace('flag_', '')}={int(frame[d].sum())}"
                                        for d in detectors))
    # Order by the authoritative detector first, so a genuinely truncated run sorts above a
    # file that merely compressed unusually well.
    show = flagged.sort_values(["flag_tail", "flag_rank", "size_ratio"],
                               ascending=[False, False, True])
    print(f"\n{'run':44s} {'modality':20s} {'real/n_time':>14s} {'pr':>8s} {'size':>7s}  detectors")
    for _, r in show.iterrows():
        fired = ",".join(d.replace("flag_", "") for d in detectors if r[d])
        rows_txt = ("--" if not np.isfinite(r["real_rows"])
                    else f"{int(r['real_rows'])}/{int(r['n_time'])}")
        pr_txt = "--" if not np.isfinite(r["participation_ratio"]) else f"{r['participation_ratio']:.3f}"
        print(f"  {r['run']:42s} {r['modality']:20s} {rows_txt:>14s} {pr_txt:>8s} "
              f"{r['size_ratio']:6.2f}x  {fired}")

    # Subjects whose every modality fires are the sub-46 case: a short session, not one bad
    # channel.  That distinction decides repair-the-run against exclude-the-subject.
    per_run = flagged.groupby(["corpus", "subject", "run_id"]).size()
    whole = per_run[per_run >= len(MODALITIES) - 1]
    if not whole.empty:
        print("\n  runs flagged in nearly every modality (short session, not one bad channel):")
        for (corpus, subject, run_id), n in whole.items():
            print(f"    {corpus:12s} {subject:10s} {run_id:40s} {n}/{len(MODALITIES)} modalities")


if __name__ == "__main__":
    main()
