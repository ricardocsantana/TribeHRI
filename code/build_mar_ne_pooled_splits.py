#!/usr/bin/env python
"""Build Grid 2's MAR+NE pooled row: one training set spanning both corpora and both
conditions, scored on all four of the grid's test columns.

Four split files over the `mar_ne_pooled` union tree (70 subjects, 727 runs):

  mar_ne_pooled_b2marhh_5fold   test = held-out Marseille HUMAN runs
  mar_ne_pooled_b2marhr_5fold   test = held-out Marseille ROBOT runs
  mar_ne_pooled_b2nehh_5fold    test = held-out NeuroEngage HH runs
  mar_ne_pooled_b2nehr_5fold    test = held-out NeuroEngage HR runs

All four share train+validation fold-for-fold, so the row is ONE model scored four ways.

TEST SETS ARE NOT REDRAWN. Each column's held-out runs are lifted verbatim (subject
prefix aside) from the split that already defines that column elsewhere in the grids:

  MAR-HH  <- marseille_paired_h2h_5fold   (same runs as h2h and b2h)
  MAR-HR  <- marseille_paired_h2r_5fold   (same runs as h2r and b2r)
  NE-HH   <- neuroengage_loro_h2h_5fold   (same runs as ne_loro_h2h and b2h)
  NE-HR   <- neuroengage_loro_r2r_5fold   (same runs as ne_loro_r2r and b2r)

That is what makes "does adding the other corpus help?" a within-column comparison
against the single-corpus rows rather than two unrelated numbers.

Training excludes fold i's held-out runs from ALL FOUR groups at once, so no column's
test set leaks into another column's training.

VALIDATION: 32 runs, 8 per group, so model selection sees all four cells. The NE half is
drawn only from subjects this fold does not test -- NE subjects have exactly 3 runs, and
a free draw can take both of a tested subject's remaining runs and leave their readout
row untrained (this is a real failure the NE LORO builder hit, not a hypothetical).
Marseille subjects have ~24 runs each and are tested in every fold by construction, so
that restriction is neither possible nor needed there.

CAPACITY: 70 subjects means a 71-row predictor -- 71 x 2048 x 20484 = 2.98B parameters,
~11.9 GB fp32, and roughly 48 GB once gradients and Adam states are counted, against
~31 GB for the 46-row NE pooled arm. Submit with --gpus=A100-SXM4-80GB:1; this will not
fit a 40 GB node.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import random
from pathlib import Path

TREE = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/datasets_clean/mar_ne_pooled")
SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")

SEED = 2026
N_FOLDS = 5
N_VALIDATION_PER_GROUP = 8
NE_HH_MAX = 33

# column -> (source split file, run-id prefix)
COLUMNS = {
    "marhh": ("marseille_paired_h2h_5fold.json", "mar-"),
    "marhr": ("marseille_paired_h2r_5fold.json", "mar-"),
    "nehh": ("neuroengage_loro_h2h_5fold.json", "ne-"),
    "nehr": ("neuroengage_loro_r2r_5fold.json", "ne-"),
}


def inventory() -> list[str]:
    return sorted(
        os.path.basename(p)[: -len("_brain.parquet")]
        for p in glob.glob(str(TREE / "sub-*" / "brain" / "*_brain.parquet"))
        + glob.glob(str(TREE / "*-sub-*" / "brain" / "*_brain.parquet"))
    )


def column_tests() -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for column, (filename, prefix) in COLUMNS.items():
        folds = json.loads((SPLITS / filename).read_text())["folds"]
        out[column] = [sorted(prefix + run for run in f["test"]) for f in folds]
    return out


def write(name: str, folds: list[dict], description: str) -> None:
    subjects = sorted({run.split("_")[0] for f in folds for part in f.values()
                       if isinstance(part, list) for run in part})
    manifest = {
        "schema_version": 1,
        "dataset": "mar_ne_pooled",
        "strategy": "cross_corpus_pooled_run_kfold_loro",
        "seed": SEED,
        "n_folds": N_FOLDS,
        "n_validation_runs": len(folds[0]["validation"]),
        "n_runs": len({run for f in folds for run in f["test"]}),
        "n_subjects": len(subjects),
        "description": description,
        "folds": folds,
    }
    manifest["split_hash"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    (SPLITS / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{name:34s} test/fold={[len(f['test']) for f in folds]} "
          f"train={len(folds[0]['train'])} val={len(folds[0]['validation'])} "
          f"subjects={len(subjects)} hash={manifest['split_hash']}")


def main() -> None:
    all_runs = inventory()
    tests = column_tests()
    groups = {c: sorted({r for fold in folds for r in fold}) for c, folds in tests.items()}
    print(f"inventory: {len(all_runs)} runs, {len({r.split('_')[0] for r in all_runs})} subjects")
    for column, runs in groups.items():
        print(f"  {column:6s} {len(runs):4d} runs, {len({r.split('_')[0] for r in runs}):3d} subjects")

    covered = set().union(*groups.values())
    unaccounted = sorted(set(all_runs) - covered)
    assert not unaccounted, f"{len(unaccounted)} runs in tree but in no column, e.g. {unaccounted[:5]}"

    rng = random.Random(SEED + 2)
    per_column: dict[str, list[dict]] = {c: [] for c in COLUMNS}
    for fold in range(N_FOLDS):
        held_out = set().union(*(set(tests[c][fold]) for c in COLUMNS))
        pool = sorted(set(all_runs) - held_out)
        tested_ne = {r.split("_")[0] for c in ("nehh", "nehr") for r in tests[c][fold]}

        validation: list[str] = []
        for column in COLUMNS:
            candidates = [r for r in pool if r in set(groups[column])]
            if column.startswith("ne"):
                candidates = [r for r in candidates if r.split("_")[0] not in tested_ne]
            validation += rng.sample(candidates, N_VALIDATION_PER_GROUP)
        validation = sorted(validation)
        train = sorted(set(pool) - set(validation))

        for column in COLUMNS:
            per_column[column].append(
                {"fold": fold, "train": train, "validation": validation, "test": tests[column][fold]}
            )

    labels = {
        "marhh": "Marseille HUMAN", "marhr": "Marseille ROBOT",
        "nehh": "NeuroEngage HH", "nehr": "NeuroEngage HR",
    }
    for column in COLUMNS:
        write(f"mar_ne_pooled_b2{column}_5fold", per_column[column],
              f"Pooled MAR+NE training (both corpora, both conditions); test = held-out "
              f"{labels[column]} runs. Test set identical to that column's single-corpus rows.")

    # --- invariants ---
    base = per_column["marhh"]
    for column in COLUMNS:
        for a, b in zip(base, per_column[column]):
            assert a["train"] == b["train"] and a["validation"] == b["validation"], \
                f"{column} must share train+validation with every other column"
    for column in COLUMNS:
        for f in per_column[column]:
            leak = (set(f["train"]) | set(f["validation"])) & set(f["test"])
            assert not leak, f"{column}: test leaked into training, e.g. {sorted(leak)[:5]}"
    for fold in range(N_FOLDS):
        train = set(base[fold]["train"]) | set(base[fold]["validation"])
        for column in COLUMNS:
            other = set(tests[column][fold])
            assert not (train & other), f"fold {fold}: {column} test leaked into shared training"
    for column in COLUMNS:
        scored = sorted(r for f in per_column[column] for r in f["test"])
        assert scored == groups[column], f"{column}: every run must be scored exactly once"
    for column in COLUMNS:
        for f in per_column[column]:
            for subject in {r.split("_")[0] for r in f["test"]}:
                own = [r for r in f["train"] if r.split("_")[0] == subject]
                assert own, f"{subject} tested with no own runs in training -- not LORO"
    counts = collections.Counter(r.split("-")[0] for r in base[0]["train"])
    print(f"\nchecks OK: one shared training set per fold ({counts['mar']} Marseille + "
          f"{counts['ne']} NeuroEngage runs), no leakage from any column, every run scored once, "
          f"every tested subject has own runs in training")


if __name__ == "__main__":
    main()
