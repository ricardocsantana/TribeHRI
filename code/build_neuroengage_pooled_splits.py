#!/usr/bin/env python
"""Build the NE "train on BOTH conditions" splits (b2h / b2r), the NE analogue of
Marseille's marseille_paired_b2* row.

Construction: a fold-by-fold UNION of the two existing NE LOSO splits.

    b2* fold i  train      = dialog2brain_loso fold i train      + neuroengage_robot fold i train
                validation = dialog2brain_loso fold i validation + neuroengage_robot fold i validation
    b2h fold i  test       = dialog2brain_loso fold i test        (held-out NE-HH subjects' runs)
    b2r fold i  test       = neuroengage_robot fold i test        (held-out NE-HR subjects' runs)

Doing it as a union rather than a fresh partition is what makes the grid comparable:
b2h is scored on exactly the same held-out HH runs as the ne_hh_loso and
s2rev_zeroshot_dialog2brain cells, and b2r on exactly the same held-out HR runs as the
S1 and S2 cells. So every cell in a given column shares its test set.

train/validation are identical between b2h and b2r fold-for-fold, mirroring the
h2h/h2r and r2r/r2h pairs, so the two runs train the same model and differ only in
what is scored.

LOSO is preserved on both sides: a fold's held-out subjects come from each source
split's own held_out_subjects and contribute nothing to train or validation.

Note validation is 16 runs (8 from each cohort) rather than the 8 used elsewhere, so
model selection sees both conditions. Flagged rather than silently assumed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
HH = SPLITS / "dialog2brain_loso_5fold.json"
HR = SPLITS / "neuroengage_robot_5fold.json"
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
        # LOSO on both sides: no held-out subject anywhere in train/validation.
        assert not ({r.split("_", 1)[0] for r in train + validation} & set(held)), f"fold {fold} leak"
        assert not (set(train) & set(validation)), f"fold {fold} train/val overlap"
        common = dict(fold=fold, held_out_subjects=held, train=train, validation=validation)
        folds_b2h.append({**common, "test": sorted(a["test"])})
        folds_b2r.append({**common, "test": sorted(b["test"])})

    def write(name: str, folds: list[dict], eval_condition: str, desc: str) -> None:
        payload = {
            "schema_version": 1,
            "dataset": name.removesuffix("_5fold"),
            "strategy": "leave_subject_out_pooled_conditions",
            "eval_condition": eval_condition,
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

    write("neuroengage_pooled_b2h_5fold", folds_b2h, "human",
          "Train on BOTH NE conditions, test on held-out NE-HH runs. Same HH test folds as "
          "ne_hh_loso and s2rev_zeroshot_dialog2brain.")
    write("neuroengage_pooled_b2r_5fold", folds_b2r, "robot",
          "Train on BOTH NE conditions, test on held-out NE-HR runs. Same HR test folds as the "
          "S1 and S2 cells. train/validation identical to the b2h file fold-for-fold.")

    for a, b in zip(folds_b2h, folds_b2r):
        assert a["train"] == b["train"] and a["validation"] == b["validation"], "train/val diverged"
    print("\nchecks OK: LOSO preserved both cohorts; train/val identical across the two files")


if __name__ == "__main__":
    main()
