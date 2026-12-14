#!/usr/bin/env python
"""Build a genuine leave-subject-out 5-fold split for NE-HH (dialog2brain).

Why this exists. Every NE-HH number in the project comes from
`dialog2brain_tribe_10fold`, which is subject_balanced_run_kfold -- a test subject's
OTHER runs sit in that fold's training set, so their per-subject readout row is
trained. That inflates the headline 0.1848: swapping only the readout for the generic
row on those same folds drops it to 0.0869 (`best_average_subject_dialog2brain`).
0.0869 is an upper bound on true LOSO, not the LOSO number, because the trunk still
saw those subjects. This split gives the real thing, and completes the train-HH ->
test-HH diagonal cell of the NE 2x2.

Fold structure mirrors build_tribehri_splits.py's LOSO recipe (the robot arms): the
26 subjects are partitioned into 5 held-out groups, a fold's test is every run of its
held-out subjects, and validation is drawn from the REMAINING subjects' runs so no
held-out subject contributes anything to training or model selection.

Run list is taken from dialog2brain_tribe_10fold.json's own union, so this split
covers exactly the runs the existing NE-HH results were computed on -- no new
coverage assumptions.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SRC = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2/outputs/splits/dialog2brain_tribe_10fold.json")
OUT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits/dialog2brain_loso_5fold.json")
SEED = 2026
N_FOLDS = 5
N_VALIDATION = 8


def main() -> None:
    src = json.loads(SRC.read_text())
    runs = sorted({r for f in src["folds"] for k in ("train", "validation", "test") for r in f[k]})
    by_sub: dict[str, list[str]] = defaultdict(list)
    for r in runs:
        by_sub[r.split("_", 1)[0]].append(r)
    subjects = sorted(by_sub)

    rng = random.Random(SEED)
    shuffled = subjects[:]
    rng.shuffle(shuffled)
    groups = [sorted(shuffled[i::N_FOLDS]) for i in range(N_FOLDS)]

    folds = []
    for fold in range(N_FOLDS):
        held = set(groups[fold])
        test = sorted(r for s in held for r in by_sub[s])
        pool = sorted(r for s in subjects if s not in held for r in by_sub[s])
        validation = sorted(rng.sample(pool, N_VALIDATION))
        train = sorted(set(pool) - set(validation))
        # The invariant that makes this LOSO: no held-out subject anywhere in train/val.
        assert not ({r.split("_", 1)[0] for r in train + validation} & held)
        folds.append({
            "fold": fold,
            "held_out_subjects": sorted(held),
            "train": train,
            "validation": validation,
            "test": test,
        })

    payload = {
        "schema_version": 1,
        "dataset": "dialog2brain_loso",
        "strategy": "leave_subject_out",
        "description": (
            "Genuine 5-fold LOSO over NE-HH's 26 subjects, run list taken from "
            "dialog2brain_tribe_10fold.json. Gives the confound-matched NE-HH ceiling that "
            "the non-LOSO 0.1848 and the 0.0869 generic-readout proxy both fail to provide."
        ),
        "seed": SEED,
        "n_folds": N_FOLDS,
        "n_validation_runs": N_VALIDATION,
        "n_subjects": len(subjects),
        "n_runs": len(runs),
        "folds": folds,
    }
    payload["split_hash"] = hashlib.sha1(json.dumps(folds, sort_keys=True).encode()).hexdigest()[:16]
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"written: {OUT}  ({len(runs)} runs, {len(subjects)} subjects, hash {payload['split_hash']})")
    for f in folds:
        print(f"  fold {f['fold']}: held_out={len(f['held_out_subjects'])} "
              f"train={len(f['train'])} val={len(f['validation'])} test={len(f['test'])}  "
              f"{','.join(s.replace('sub-','') for s in f['held_out_subjects'])}")


if __name__ == "__main__":
    main()
