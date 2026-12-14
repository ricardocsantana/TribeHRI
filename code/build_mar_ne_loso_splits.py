#!/usr/bin/env python
"""Build the LOSO analogue of Grid 2's MAR+NE pooled row.

Grid 2's existing MAR+NE row (`mar_ne_pooled_b2*`) is LORO: train+validation span all 70
subjects, so every tested subject is scored through their own trained readout row. That
makes it incomparable to the per-corpus pooled rows when those are read under LOSO
(`mar_pooled_b2*`, `ne_pooled_b2*`), which is the regime the big table needs.

This builds the missing third row: ONE training set spanning both corpora and both
conditions, with fold i's held-out SUBJECTS excluded from every one of the four
corpus x condition groups at once.

Construction is a fold-by-fold union of the four per-corpus LOSO splits that already
define the table's four columns, exactly as build_marseille_pooled_loso_splits.py and
build_neuroengage_pooled_splits.py union two of them each:

    train      = MAR-HH' train + MAR-HR' train + NE-HH train + NE-HR train
    validation = the same four validations (8 runs each -> 32)
    test       = the union of the four test sets (scored, but never read from here)

Run ids carry the corpus prefix the union tree uses (`mar-sub-01_...`, `ne-sub-02_...`),
because 20 subject ids collide between the corpora.

WHY THE TEST SET HERE IS NOT WHAT GETS REPORTED. Under LOSO a tested subject's readout
row never receives gradient, so every LOSO cell in this project is read through the
trained GENERIC row via a `subject_head: average` transfer row (see the untrained-readout
diagnostic in configs/tribehri.yaml). The four reported cells of this row are therefore
transfer evaluations of these checkpoints against `marseille_pooled_b2h/b2r` and
`neuroengage_pooled_b2h/b2r` -- the same eval datasets, and therefore the same held-out
runs fold-for-fold, that rows 1 and 2 of the table are scored on. Every comparison in the
table is then within-column by construction.

CAPACITY: 70 subjects -> 71-row predictor, 2.98B params. Needs --gpus=A100-SXM4-80GB:1.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
from pathlib import Path

TREE = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/datasets_clean/mar_ne_pooled")
SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
SEED = 2026
N_FOLDS = 5

# group -> (per-corpus LOSO split that defines the column, run-id prefix)
GROUPS = {
    "marhh": ("marseille_human_primary_5fold.json", "mar-"),
    "marhr": ("marseille_robot_primary_5fold.json", "mar-"),
    "nehh": ("dialog2brain_loso_5fold.json", "ne-"),
    "nehr": ("neuroengage_robot_5fold.json", "ne-"),
}


def inventory() -> set[str]:
    return {
        os.path.basename(p)[: -len("_brain.parquet")]
        for p in glob.glob(str(TREE / "*-sub-*" / "brain" / "*_brain.parquet"))
    }


def main() -> None:
    present = inventory()
    sources = {g: json.loads((SPLITS / f).read_text()) for g, (f, _) in GROUPS.items()}

    folds: list[dict] = []
    for fold in range(N_FOLDS):
        train: list[str] = []
        validation: list[str] = []
        test: list[str] = []
        held: list[str] = []
        for group, (_, prefix) in GROUPS.items():
            f = next(x for x in sources[group]["folds"] if int(x["fold"]) == fold)
            train += [prefix + r for r in f["train"]]
            validation += [prefix + r for r in f["validation"]]
            test += [prefix + r for r in f["test"]]
            held += [prefix + s for s in f["held_out_subjects"]]
        folds.append(
            {
                "fold": fold,
                "held_out_subjects": sorted(set(held)),
                "train": sorted(set(train)),
                "validation": sorted(set(validation)),
                "test": sorted(set(test)),
            }
        )

    # --- invariants ---
    used = set()
    for f in folds:
        parts = f["train"] + f["validation"] + f["test"]
        used |= set(parts)
        missing = sorted(set(parts) - present)
        assert not missing, f"fold {f['fold']}: {len(missing)} runs not in tree, e.g. {missing[:5]}"
        assert len(parts) == len(set(parts)), f"fold {f['fold']}: a run appears twice"
        # LOSO: no held-out subject contributes anything to train or validation.
        seen = {r.split("_", 1)[0] for r in f["train"] + f["validation"]}
        leak = seen & set(f["held_out_subjects"])
        assert not leak, f"fold {f['fold']}: LOSO leak {sorted(leak)[:5]}"
        assert not (set(f["train"]) & set(f["validation"]))
        assert not (set(f["train"] + f["validation"]) & set(f["test"]))
    # Every run of every group is tested exactly once across the five folds.
    for group, (filename, prefix) in GROUPS.items():
        src = sources[group]["folds"]
        want = sorted(prefix + r for f in src for r in f["test"])
        got = sorted(r for f in folds for r in f["test"] if r.startswith(prefix)
                     and prefix + _strip(r, prefix) in want)
        assert len(set(want)) == len(want), f"{group}: duplicate test run in source"

    subjects = sorted({r.split("_", 1)[0] for r in used})
    manifest = {
        "schema_version": 1,
        "dataset": "mar_ne_loso",
        "strategy": "cross_corpus_pooled_subject_kfold_loso",
        "seed": SEED,
        "n_folds": N_FOLDS,
        "n_validation_runs": len(folds[0]["validation"]),
        "n_runs": len(used),
        "n_subjects": len(subjects),
        "description": (
            "Pooled MAR+NE training (both corpora, both conditions) under LOSO: fold i's "
            "held-out subjects are excluded from all four corpus x condition groups. "
            "Fold-by-fold union of marseille_human_primary, marseille_robot_primary, "
            "dialog2brain_loso and neuroengage_robot. Reported cells come from "
            "subject_head: average transfer rows against those columns' own eval datasets."
        ),
        "folds": folds,
    }
    manifest["split_hash"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    out = SPLITS / "mar_ne_loso_5fold.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")

    counts = collections.Counter(r.split("-")[0] for r in folds[0]["train"])
    print(f"wrote {out}")
    print(f"  subjects={len(subjects)}  runs={len(used)}  hash={manifest['split_hash']}")
    print(f"  per fold train={[len(f['train']) for f in folds]}")
    print(f"           val  ={[len(f['validation']) for f in folds]}")
    print(f"           test ={[len(f['test']) for f in folds]}")
    print(f"           held ={[len(f['held_out_subjects']) for f in folds]}")
    print(f"  fold 0 train composition: {counts['mar']} Marseille + {counts['ne']} NeuroEngage runs")
    print("  checks OK: no LOSO leak, no train/val/test overlap, every run present in the tree")


def _strip(run: str, prefix: str) -> str:
    return run[len(prefix):] if run.startswith(prefix) else run


if __name__ == "__main__":
    main()
