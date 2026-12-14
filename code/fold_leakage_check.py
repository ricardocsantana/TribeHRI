#!/usr/bin/env python
"""Does any fold evaluate a participant its own model was trained on?

Fold 0 of the robot-trained-scoring-human arm is the strongest fold in both corpora,
which is the signature train/test subject overlap would produce.  The cohorts are meant
to be disjoint by construction -- NeuroEngage's conditions are different people, and
Marseille's LOSO split is a 13/12 cohort cut -- so this should find nothing.  It is the
one failure mode that would invalidate a reported number rather than merely explain it,
so it is checked rather than assumed.

For every split tree: per fold, the training subjects, the validation subjects and the
test subjects, and any subject appearing on both sides.

Read-only.  sbatch code/fold_leakage_check.sbatch
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
SPLITS = ROOT / "splits"

# The trees behind the two human columns and their transfer arms.
TREES = [
    "marseille_human_primary_5fold.json",
    "marseille_robot_primary_5fold.json",
    "dialog2brain_loso_5fold.json",
    "neuroengage_robot_5fold.json",
]


def subject_of(entry) -> str:
    """Pull the participant id out of whatever shape the split entry has."""
    text = entry if isinstance(entry, str) else json.dumps(entry)
    match = re.search(r"(sub-\d+)", text)
    return match.group(1) if match else text


def main() -> None:
    for name in TREES:
        path = SPLITS / name
        if not path.exists():
            print(f"\n=== {name}: not present, skipped ===")
            continue
        data = json.loads(path.read_text())
        print(f"\n=== {name} ===")
        folds = data.get("folds", data)
        iterator = folds.items() if isinstance(folds, dict) else enumerate(folds)
        for key, fold in iterator:
            sets = {}
            for role in ("train", "val", "validation", "test", "eval"):
                if role in fold:
                    sets[role] = {subject_of(e) for e in fold[role]}
            train = sets.get("train", set())
            test = sets.get("test", sets.get("eval", set()))
            val = sets.get("val", sets.get("validation", set()))
            overlap_test = sorted(train & test)
            overlap_val = sorted(train & val)
            print(f"  fold {key}: train={len(train):3d} val={len(val):3d} test={len(test):3d}"
                  f"  train/test overlap: {overlap_test or 'none'}"
                  f"  train/val overlap: {overlap_val or 'none'}")
            if test:
                print(f"    test subjects: {sorted(test)}")


if __name__ == "__main__":
    main()
