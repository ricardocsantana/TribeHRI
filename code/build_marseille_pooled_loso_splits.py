#!/usr/bin/env python
"""Build the Marseille "train on BOTH conditions" splits under LOSO (not within-subject).

This is the Marseille analogue of neuroengage_pooled_b2*, so the two corpora can be
compared in the SAME regime: disjoint subject groups, generic readout.

Marseille's primary design splits its 25 subjects into disjoint groups -- MAR-HH'
(13 subjects, human runs) and MAR-HR' (12 subjects, robot runs). Pooled training here
therefore means HH'-subjects' human runs + HR'-subjects' robot runs, mirroring how NE
pools its two disjoint cohorts.

Construction, exactly as build_neuroengage_pooled_splits.py: a fold-by-fold UNION of
marseille_human_primary_5fold and marseille_robot_primary_5fold.

    b2* fold i  train      = HH' fold i train      + HR' fold i train
                validation = HH' fold i validation + HR' fold i validation
    b2h fold i  test       = HH' fold i test   (held-out HH' subjects' human runs)
    b2r fold i  test       = HR' fold i test   (held-out HR' subjects' robot runs)

The union keeps every cell in a column sharing its test set: b2h is scored on the same
held-out HH' runs as mar_hh_loso_avgsubj and the train-HR->test-HH cell, and b2r on the
same held-out HR' runs as s1mar and s2_mar_robot_avgsubj.

Both arms read the datasets_clean/marseille_paired union tree, which already holds both
conditions for all 25 subjects; the split files are what restrict each subject to the
condition their primary group was assigned.

NOTE this is a different design from marseille_paired_b2* (within-subject, all 25
subjects contribute BOTH conditions). Do not mix the two in one table.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
HH = SPLITS / "marseille_human_primary_5fold.json"
HR = SPLITS / "marseille_robot_primary_5fold.json"
N_FOLDS = 5


def main() -> None:
    hh = json.loads(HH.read_text())
    hr = json.loads(HR.read_text())
    folds_b2h, folds_b2r = [], []
    for fold in range(N_FOLDS):
        a = next(f for f in hh["folds"] if int(f["fold"]) == fold)
        b = next(f for f in hr["folds"] if int(f["fold"]) == fold)
        train = sorted(set(a["train"]) | set(b["train"]))
        validation = sorted(set(a["validation"]) | set(b["validation"]))
        held = sorted(set(a["held_out_subjects"]) | set(b["held_out_subjects"]))
        assert not ({r.split("_", 1)[0] for r in train + validation} & set(held)), f"fold {fold} leak"
        assert not (set(train) & set(validation)), f"fold {fold} train/val overlap"
        common = dict(fold=fold, held_out_subjects=held, train=train, validation=validation)
        folds_b2h.append({**common, "test": sorted(a["test"])})
        folds_b2r.append({**common, "test": sorted(b["test"])})

    def write(name: str, folds: list[dict], cond: str, desc: str) -> None:
        payload = {
            "schema_version": 1,
            "dataset": name.removesuffix("_5fold"),
            "strategy": "leave_subject_out_pooled_conditions",
            "eval_condition": cond,
            "description": desc,
            "seed": 2026,
            "n_folds": N_FOLDS,
            "n_validation_runs": len(folds[0]["validation"]),
            "n_subjects": len({r.split("_", 1)[0] for f in folds for k in ("train", "validation", "test") for r in f[k]}),
            "n_runs": sum(len(f["test"]) for f in folds),
            "folds": folds,
        }
        payload["split_hash"] = hashlib.sha1(json.dumps(folds, sort_keys=True).encode()).hexdigest()[:16]
        (SPLITS / f"{name}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"written: {name}.json  hash={payload['split_hash']}  subjects={payload['n_subjects']}")
        for f in folds:
            print(f"  fold {f['fold']}: held_out={len(f['held_out_subjects'])} train={len(f['train'])} "
                  f"val={len(f['validation'])} test={len(f['test'])}")

    write("marseille_pooled_b2h_5fold", folds_b2h, "human",
          "Train on BOTH Marseille conditions (HH' human runs + HR' robot runs), test on "
          "held-out HH' human runs. Same test folds as mar_hh_loso_avgsubj.")
    write("marseille_pooled_b2r_5fold", folds_b2r, "robot",
          "Train on BOTH Marseille conditions, test on held-out HR' robot runs. Same test folds "
          "as s1mar and s2_mar_robot_avgsubj. train/validation identical to the b2h file.")
    for a, b in zip(folds_b2h, folds_b2r):
        assert a["train"] == b["train"] and a["validation"] == b["validation"]
    print("\nchecks OK: LOSO preserved both groups; train/val identical across the two files")


if __name__ == "__main__":
    main()
