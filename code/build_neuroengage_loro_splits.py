#!/usr/bin/env python
"""Build the NeuroEngage leave-one-RUN-out (LORO) splits: Grid 3's NE panel diagonals
and Grid 2's NE pooled row, from one shared fold assignment.

LORO, not LOSO: runs are held out, not subjects, so every test subject also has runs in
training and is scored through their OWN trained readout row. This is the regime the
0.1848/0.1853 NE-HH number was obtained in (dialog2brain_tribe_10fold,
subject_balanced_run_kfold) -- reproduced here at 5 folds for consistency with the rest
of TribeHRI.

Four split files, all over the `neuroengage_pooled` union tree (45 subjects, both
conditions, 3 runs each -- 78 HH from sub-02..33, 57 HR from sub-34..55):

  neuroengage_loro_h2h_5fold   train = HH runs only,  test = held-out HH runs   (Grid 3 NE, HH->HH)
  neuroengage_loro_r2r_5fold   train = HR runs only,  test = held-out HR runs   (Grid 3 NE, HR->HR)
  neuroengage_loro_b2h_5fold   train = HH + HR runs,  test = held-out HH runs   (Grid 2 NE row)
  neuroengage_loro_b2r_5fold   train = HH + HR runs,  test = held-out HR runs   (Grid 2 NE row)

ONE fold assignment underlies all four, so a given column shares its test set across
every row: b2h is scored on exactly the same held-out HH runs as h2h, and b2r on exactly
the same held-out HR runs as r2r. That is what makes "pooled vs pure" a within-column
comparison rather than two unrelated numbers -- the same discipline
build_marseille_paired_splits.py applies to the Marseille grid.

Grid 3's NE OFF-diagonals (train HH -> test the same person's HR runs, and the reverse)
are NOT built and cannot be: NE-HH is sub-02..33 and NE-HR is sub-34..55, disjoint
people, so no subject has runs in both conditions. That constraint is specific to those
two cells; it does not restrict LORO itself, which only needs >=2 runs per subject.

FOLD SCHEME, forced by the data: every NE subject has exactly 3 runs, so a subject can
appear in at most 3 of the 5 folds' test sets -- unlike Marseille (~12 runs/condition),
where every subject appears in every fold. Runs are assigned to the 3 least-loaded folds
per condition, so fold sizes stay balanced (HH 15-16, HR 11-12 test runs per fold). Each
run is therefore scored exactly once across the 5 folds, and each subject's readout row
is trained on their remaining 2 runs whenever they are tested.

VALIDATION size differs by row and is stated rather than assumed: 8 runs for the pure
arms (splits.validation_runs in tribehri.yaml, same as every other pure arm) and 16 for
the pooled arms (8 per condition), so pooled model selection sees both conditions --
matching the choice build_neuroengage_pooled_splits.py already documented for the LOSO
pooled row.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import random
from pathlib import Path

TREE = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/datasets_clean/neuroengage_pooled")
SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")

SEED = 2026            # project-wide seed, same as every other TribeHRI split builder
N_FOLDS = 5
N_VALIDATION_PURE = 8
N_VALIDATION_POOLED = 16   # 8 per condition
HH_MAX_SUBJECT = 33        # sub-02..33 are NE-HH; sub-34..55 are NE-HR


def condition_of(subject: str) -> str:
    return "human" if int(subject.split("-")[1]) <= HH_MAX_SUBJECT else "robot"


def inventory() -> dict[str, list[str]]:
    runs: dict[str, list[str]] = collections.defaultdict(list)
    for path in sorted(glob.glob(str(TREE / "sub-*" / "brain" / "*_brain.parquet"))):
        run_id = os.path.basename(path)[: -len("_brain.parquet")]
        runs[run_id.split("_")[0]].append(run_id)
    return {subject: sorted(ids) for subject, ids in sorted(runs.items())}


def assign_folds(runs: dict[str, list[str]]) -> dict[str, list[list[str]]]:
    """Assign each subject's runs to distinct, least-loaded folds, per condition."""
    rng = random.Random(SEED)
    folds = {"human": [[] for _ in range(N_FOLDS)], "robot": [[] for _ in range(N_FOLDS)]}
    subjects = sorted(runs)
    rng.shuffle(subjects)
    for subject in subjects:
        cond = condition_of(subject)
        ids = list(runs[subject])
        rng.shuffle(ids)
        # least-loaded folds first; rng.random() breaks ties deterministically under SEED
        order = sorted(range(N_FOLDS), key=lambda f: (len(folds[cond][f]), rng.random()))
        for run_id, fold in zip(ids, order[: len(ids)]):
            folds[cond][fold].append(run_id)
    return {cond: [sorted(group) for group in groups] for cond, groups in folds.items()}


def write(name: str, folds: list[dict], description: str) -> None:
    subjects = sorted({run.split("_")[0] for f in folds for part in f.values() if isinstance(part, list) for run in part})
    n_runs = len({run for f in folds for run in f["test"]})
    manifest = {
        "schema_version": 1,
        "dataset": "neuroengage_pooled",
        "strategy": "subject_balanced_run_kfold_loro",
        "seed": SEED,
        "n_folds": N_FOLDS,
        "n_validation_runs": len(folds[0]["validation"]),
        "n_runs": n_runs,
        "n_subjects": len(subjects),
        "description": description,
        "folds": folds,
    }
    payload = json.dumps(manifest, sort_keys=True).encode()
    manifest["split_hash"] = hashlib.sha256(payload).hexdigest()[:16]
    path = SPLITS / f"{name}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    test_sizes = [len(f["test"]) for f in folds]
    print(f"{name:32s} test/fold={test_sizes} train={len(folds[0]['train'])} "
          f"val={len(folds[0]['validation'])} subjects={len(subjects)} hash={manifest['split_hash']}")


def main() -> None:
    runs = inventory()
    hh_runs = sorted(r for s, ids in runs.items() if condition_of(s) == "human" for r in ids)
    hr_runs = sorted(r for s, ids in runs.items() if condition_of(s) == "robot" for r in ids)
    print(f"inventory: {len(runs)} subjects, {len(hh_runs)} HH runs, {len(hr_runs)} HR runs")

    groups = assign_folds(runs)
    rng = random.Random(SEED + 1)

    pure_h, pure_r, pooled_h, pooled_r = [], [], [], []
    for fold in range(N_FOLDS):
        test_h = groups["human"][fold]
        test_r = groups["robot"][fold]
        held_out = set(test_h) | set(test_r)

        # Validation is drawn ONLY from subjects this fold does not test. With 3 runs per
        # subject that is not cosmetic: a naive draw from the whole pool can take both of a
        # tested subject's two remaining runs, leaving their readout row with no training
        # data at all -- which silently turns that subject's cell back into the untrained-row
        # LOSO case this arm exists to avoid. (Marseille, at ~12 runs/subject, never hits
        # this; NE does.) ~10 HH and ~7 HR subjects sit out each fold, so 30+/21+ runs are
        # available for an 8-run draw.
        tested_h = {r.split("_")[0] for r in test_h}
        tested_r = {r.split("_")[0] for r in test_r}

        # Pure arms: only their own condition's runs, only their own fold held out.
        pool_h = sorted(set(hh_runs) - set(test_h))
        val_h = sorted(rng.sample([r for r in pool_h if r.split("_")[0] not in tested_h], N_VALIDATION_PURE))
        pure_h.append({"fold": fold, "train": sorted(set(pool_h) - set(val_h)),
                       "validation": val_h, "test": test_h})

        pool_r = sorted(set(hr_runs) - set(test_r))
        val_r = sorted(rng.sample([r for r in pool_r if r.split("_")[0] not in tested_r], N_VALIDATION_PURE))
        pure_r.append({"fold": fold, "train": sorted(set(pool_r) - set(val_r)),
                       "validation": val_r, "test": test_r})

        # Pooled arms: BOTH conditions' fold-i runs are held out, so b2h and b2r share
        # train+validation fold-for-fold and neither leaks the other's test set.
        pool_b = sorted((set(hh_runs) | set(hr_runs)) - held_out)
        tested_b = tested_h | tested_r
        cand_bh = [r for r in pool_b if r in set(hh_runs) and r.split("_")[0] not in tested_b]
        cand_br = [r for r in pool_b if r in set(hr_runs) and r.split("_")[0] not in tested_b]
        val_b = sorted(rng.sample(cand_bh, N_VALIDATION_POOLED // 2)
                       + rng.sample(cand_br, N_VALIDATION_POOLED // 2))
        train_b = sorted(set(pool_b) - set(val_b))
        pooled_h.append({"fold": fold, "train": train_b, "validation": val_b, "test": test_h})
        pooled_r.append({"fold": fold, "train": train_b, "validation": val_b, "test": test_r})

    write("neuroengage_loro_h2h_5fold", pure_h, "LORO, HH-only training, test held-out HH runs (Grid 3 NE diagonal).")
    write("neuroengage_loro_r2r_5fold", pure_r, "LORO, HR-only training, test held-out HR runs (Grid 3 NE diagonal).")
    write("neuroengage_loro_b2h_5fold", pooled_h, "LORO, pooled HH+HR training, test held-out HH runs (Grid 2 NE row).")
    write("neuroengage_loro_b2r_5fold", pooled_r, "LORO, pooled HH+HR training, test held-out HR runs (Grid 2 NE row).")

    # --- invariants: the whole point of one shared fold assignment ---
    for a, b in zip(pure_h, pooled_h):
        assert a["test"] == b["test"], "h2h and b2h must share the test set"
    for a, b in zip(pure_r, pooled_r):
        assert a["test"] == b["test"], "r2r and b2r must share the test set"
    for a, b in zip(pooled_h, pooled_r):
        assert a["train"] == b["train"] and a["validation"] == b["validation"], \
            "b2h and b2r must share train+validation"
    for f in pure_h + pure_r + pooled_h + pooled_r:
        overlap = (set(f["train"]) | set(f["validation"])) & set(f["test"])
        assert not overlap, f"test leaked into training: {sorted(overlap)[:5]}"
    scored_h = [r for f in pure_h for r in f["test"]]
    scored_r = [r for f in pure_r for r in f["test"]]
    assert sorted(scored_h) == hh_runs, "every HH run must be scored exactly once"
    assert sorted(scored_r) == hr_runs, "every HR run must be scored exactly once"
    for f in pure_h + pure_r + pooled_h + pooled_r:
        for subject in {r.split("_")[0] for r in f["test"]}:
            own = [r for r in f["train"] if r.split("_")[0] == subject]
            assert len(own) == 2, \
                f"{subject} has {len(own)} own runs in training, expected 2 -- not LORO"
    print("\nchecks OK: shared test sets per column, shared pooled train/val, no leakage, "
          "every run scored once, every tested subject has own runs in training")


if __name__ == "__main__":
    main()
