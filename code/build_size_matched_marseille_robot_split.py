#!/usr/bin/env python
"""Build a training-size-matched MAR-HR' split, to test whether S2/S3's
MAR-HR' > NE-HR gap is (partly) just more training runs per fold.

Additive, standalone: reads the existing marseille_robot_primary_5fold.json
and neuroengage_robot_5fold.json (both already built by
build_tribehri_splits.py), and writes ONE new file --
splits_size_matched/marseille_robot_primary_5fold.json -- with the SAME
held-out subjects / test / validation per fold as the original MAR-HR' split,
but "train" seeded-randomly subsampled down to NE-HR's fold-i train-run count
(37, 37, 37, 37, 40). Test and validation are untouched so held-out-eval
numbers stay comparable to the original (non-size-matched) MAR-HR' run.

Points at a SEPARATE splits_size_matched/ directory (not splits/) using the
same filename the config's splits.dataset_defaults expects
(marseille_robot_primary_5fold), so a manifest row just needs
`set: splits.output_dir=.../TribeHRI/splits_size_matched` to pick this up --
no code changes, no new CLI flag.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SPLITS_DIR = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
OUT_DIR = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits_size_matched")
SEED = 2026  # same project-wide seed as build_tribehri_splits.py


def main() -> None:
    ne = json.loads((SPLITS_DIR / "neuroengage_robot_5fold.json").read_text())
    mar = json.loads((SPLITS_DIR / "marseille_robot_primary_5fold.json").read_text())

    ne_train_sizes = {f["fold"]: len(f["train"]) for f in ne["folds"]}

    rng = random.Random(SEED)
    new_folds = []
    for fold in mar["folds"]:
        target_n = ne_train_sizes[fold["fold"]]
        train = fold["train"][:]
        if target_n > len(train):
            raise ValueError(
                f"fold {fold['fold']}: MAR-HR' only has {len(train)} train runs, "
                f"cannot subsample up to NE-HR's {target_n}"
            )
        subsampled = sorted(rng.sample(train, target_n))
        new_folds.append(
            {
                "fold": fold["fold"],
                "held_out_subjects": fold["held_out_subjects"],
                "train": subsampled,
                "validation": fold["validation"],
                "test": fold["test"],
                "train_full_n": len(train),
                "train_subsampled_n": target_n,
            }
        )

    manifest = {
        "schema_version": 1,
        "dataset": "marseille_robot_primary",
        "strategy": "leave_subject_out_size_matched_to_neuroengage_robot",
        "description": (
            "Same MAR-HR' 5-fold LOSO test/validation as marseille_robot_primary_5fold.json; "
            "train seeded-randomly subsampled per fold to NE-HR's train-run count, to test "
            "whether the MAR-HR' > NE-HR gap is a training-data-volume confound "
            "(EXPERIMENT_DESIGN.md Sec 4 H3 size-confound-control idea, applied to H1 instead)."
        ),
        "seed": SEED,
        "n_folds": mar["n_folds"],
        "n_validation_runs": mar["n_validation_runs"],
        "n_subjects": mar["n_subjects"],
        "folds": new_folds,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "marseille_robot_primary_5fold.json"
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    for f in new_folds:
        print(f"fold {f['fold']}: train {f['train_full_n']} -> {f['train_subsampled_n']} "
              f"(target from NE-HR fold {f['fold']}), val {len(f['validation'])}, test {len(f['test'])}")
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
