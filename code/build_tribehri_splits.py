#!/usr/bin/env python
"""Build TribeHRI's new split manifests.

Additive only: writes new files under TribeHRI/splits/. Never touches
dialog2brain/tribev2/outputs/splits/ or any existing manifest there.

Produces:
  1. splits/marseille_subject_group_split.json
       Seeded random 13/12 partition of all 25 Marseille subjects (sub-01..25)
       into MAR-HH' (human-condition-only) / MAR-HR' (robot-condition-only)
       groups. Not a CV split -- a one-shot subject assignment.
  2. splits/neuroengage_robot_5fold.json
       5-fold leave-subject-out (LOSO) over datasets_clean/neuroengage_robot's
       19 subjects / 57 runs.
  3. splits/marseille_human_primary_5fold.json
       5-fold LOSO over datasets_clean/marseille_human runs, restricted to the
       MAR-HH' subject subset from (1).
  4. splits/marseille_robot_primary_5fold.json
       5-fold LOSO over datasets_clean/marseille_robot runs, restricted to the
       MAR-HR' subject subset from (1).

Schema for (2)-(4) matches dialog2brain/tribev2's existing k-fold manifests
(schema_version, dataset, strategy, seed, n_folds, n_validation_runs, n_runs,
n_subjects, folds: [{fold, train, validation, test}]) exactly enough for
dialog2brain.linear_ridge._load_split / dialog2brain.tribe_finetune._split_file
to consume unmodified -- that loader only reads manifest["folds"] and each
fold's train/validation/test id lists, ignoring any other keys. strategy is
set to "leave_subject_out" (vs. the existing "subject_balanced_run_kfold") to
make the difference auditable, and each fold additionally records
"held_out_subjects" for the same reason. Run-id strings are the same
"<subject>_..." stems produced by parse_brain_file in dialog2brain/data.py, so
these manifests are drop-in compatible with the existing loader with zero code
changes on the read side.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

DATASETS_CLEAN = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/datasets_clean")
SPLITS_DIR = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")

SEED = 2026  # matches dialog2brain/tribev2/configs/paper.yaml's splits.seed, reused here
# for consistency; documented explicitly since design doc left seed choice to
# implementation time.
N_VALIDATION_RUNS = 8  # matches paper.yaml's splits.validation_runs convention


def _run_ids(cell: str) -> list[tuple[str, str]]:
    """Return sorted (subject, run_id) pairs for a datasets_clean/<cell>."""
    root = DATASETS_CLEAN / cell
    pairs = []
    for path in sorted(root.glob("sub-*/brain/*_brain.parquet")):
        subject = path.parts[-3]
        run_id = path.name[: -len("_brain.parquet")]
        pairs.append((subject, run_id))
    return sorted(pairs)


def _hash_manifest(manifest: dict[str, Any]) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_subject_group_split(seed: int = SEED) -> dict[str, Any]:
    marseille_human_subjects = sorted({s for s, _ in _run_ids("marseille_human")})
    marseille_robot_subjects = sorted({s for s, _ in _run_ids("marseille_robot")})
    assert marseille_human_subjects == marseille_robot_subjects, (
        "Expected the same 25 subjects in marseille_human and marseille_robot"
    )
    subjects = marseille_human_subjects
    assert len(subjects) == 25, f"Expected 25 Marseille subjects, got {len(subjects)}"

    rng = random.Random(seed)
    shuffled = subjects[:]
    rng.shuffle(shuffled)
    # 13/12 split: first 13 of the seeded shuffle -> MAR-HH', remaining 12 -> MAR-HR'.
    mar_hh_prime = sorted(shuffled[:13])
    mar_hr_prime = sorted(shuffled[13:])

    manifest = {
        "schema_version": 1,
        "description": (
            "Seeded random 13/12 partition of all 25 Marseille subjects into "
            "disjoint MAR-HH' (human-condition-only training/eval) and "
            "MAR-HR' (robot-condition-only) groups, per EXPERIMENT_DESIGN.md "
            "Sec 2. Not odd/even conv-ID parity -- a plain seeded shuffle, to "
            "avoid confounding with session-order."
        ),
        "seed": seed,
        "strategy": "seeded_random_subject_partition",
        "n_subjects": len(subjects),
        "groups": {
            "MAR-HH_prime": mar_hh_prime,
            "MAR-HR_prime": mar_hr_prime,
        },
    }
    manifest["split_hash"] = _hash_manifest(manifest)
    return manifest


def build_loso_manifest(
    pairs: list[tuple[str, str]],
    *,
    dataset: str,
    n_folds: int,
    seed: int,
    n_validation_runs: int,
) -> dict[str, Any]:
    by_subject: dict[str, list[str]] = {}
    for subject, run_id in pairs:
        by_subject.setdefault(subject, []).append(run_id)
    subjects = sorted(by_subject)
    if len(subjects) < n_folds:
        raise ValueError(f"Cannot LOSO-split {len(subjects)} subjects into {n_folds} folds")

    rng = random.Random(seed)
    shuffled_subjects = subjects[:]
    rng.shuffle(shuffled_subjects)
    held_out_groups: list[list[str]] = [[] for _ in range(n_folds)]
    for index, subject in enumerate(shuffled_subjects):
        held_out_groups[index % n_folds].append(subject)
    held_out_groups = [sorted(group) for group in held_out_groups]

    all_ids = {run_id for _, run_id in pairs}
    tested: list[str] = []
    folds = []
    for fold_index, held_out in enumerate(held_out_groups):
        held_out_set = set(held_out)
        test = sorted(run_id for subject, run_id in pairs if subject in held_out_set)
        remaining = [(subject, run_id) for subject, run_id in pairs if subject not in held_out_set]

        fold_rng = random.Random(seed + 10_000 + fold_index)
        remaining_shuffled = remaining[:]
        fold_rng.shuffle(remaining_shuffled)
        validation: list[str] = []
        used_subjects: set[str] = set()
        target_validation = min(n_validation_runs, len(remaining))
        for subject, run_id in remaining_shuffled:
            if subject in used_subjects:
                continue
            validation.append(run_id)
            used_subjects.add(subject)
            if len(validation) == target_validation:
                break
        if len(validation) < target_validation:
            validation_ids = set(validation)
            for subject, run_id in remaining_shuffled:
                if run_id in validation_ids:
                    continue
                validation.append(run_id)
                if len(validation) == target_validation:
                    break

        validation_ids = set(validation)
        train = sorted(run_id for subject, run_id in remaining if run_id not in validation_ids)
        validation = sorted(validation)

        test_ids = set(test)
        assert not (test_ids & validation_ids), f"fold {fold_index}: test/validation overlap"
        assert not (test_ids & set(train)), f"fold {fold_index}: test/train overlap"
        assert not (validation_ids & set(train)), f"fold {fold_index}: validation/train overlap"
        # LOSO invariant: no held-out subject's runs may appear in train or validation.
        assert all(run_id.split("_", 1)[0] in held_out_set for run_id in test), (
            f"fold {fold_index}: test contains a run whose subject isn't held out"
        )
        assert not any(run_id.split("_", 1)[0] in held_out_set for run_id in train + validation), (
            f"fold {fold_index}: a held-out subject leaked into train/validation"
        )

        tested.extend(test)
        folds.append(
            {
                "fold": fold_index,
                "held_out_subjects": held_out,
                "train": train,
                "validation": validation,
                "test": test,
            }
        )

    if set(tested) != all_ids or len(tested) != len(all_ids):
        raise AssertionError("Every run must appear in exactly one test fold")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": dataset,
        "strategy": "leave_subject_out",
        "seed": seed,
        "n_folds": n_folds,
        "n_validation_runs": n_validation_runs,
        "n_runs": len(pairs),
        "n_subjects": len(subjects),
        "folds": folds,
    }
    manifest["split_hash"] = _hash_manifest(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TribeHRI's new split manifests.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    subject_split = build_subject_group_split()
    mar_hh_prime = set(subject_split["groups"]["MAR-HH_prime"])
    mar_hr_prime = set(subject_split["groups"]["MAR-HR_prime"])

    ne_robot_pairs = _run_ids("neuroengage_robot")
    mar_human_pairs = _run_ids("marseille_human")
    mar_robot_pairs = _run_ids("marseille_robot")

    ne_robot_manifest = build_loso_manifest(
        ne_robot_pairs, dataset="neuroengage_robot", n_folds=5, seed=SEED, n_validation_runs=N_VALIDATION_RUNS
    )
    mar_hh_pairs_subset = [(s, r) for s, r in mar_human_pairs if s in mar_hh_prime]
    mar_hr_pairs_subset = [(s, r) for s, r in mar_robot_pairs if s in mar_hr_prime]
    mar_hh_manifest = build_loso_manifest(
        mar_hh_pairs_subset, dataset="marseille_human_primary", n_folds=5, seed=SEED, n_validation_runs=N_VALIDATION_RUNS
    )
    mar_hr_manifest = build_loso_manifest(
        mar_hr_pairs_subset, dataset="marseille_robot_primary", n_folds=5, seed=SEED, n_validation_runs=N_VALIDATION_RUNS
    )

    outputs = {
        "marseille_subject_group_split.json": subject_split,
        "neuroengage_robot_5fold.json": ne_robot_manifest,
        "marseille_human_primary_5fold.json": mar_hh_manifest,
        "marseille_robot_primary_5fold.json": mar_hr_manifest,
    }

    summary = {}
    for name, manifest in outputs.items():
        if "folds" in manifest:
            summary[name] = {
                "n_runs": manifest["n_runs"],
                "n_subjects": manifest["n_subjects"],
                "test_sizes": [len(f["test"]) for f in manifest["folds"]],
                "held_out_subjects_per_fold": [f["held_out_subjects"] for f in manifest["folds"]],
                "split_hash": manifest["split_hash"],
            }
        else:
            summary[name] = {
                "n_subjects": manifest["n_subjects"],
                "MAR-HH_prime": manifest["groups"]["MAR-HH_prime"],
                "MAR-HR_prime": manifest["groups"]["MAR-HR_prime"],
                "split_hash": manifest["split_hash"],
            }

    if not args.dry_run:
        for name, manifest in outputs.items():
            path = SPLITS_DIR / name
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        summary["written"] = [str(SPLITS_DIR / name) for name in outputs]

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
