#!/usr/bin/env python
"""Build the two Marseille paired within-subject splits (EXPERIMENT_DESIGN.md Sec 2's
never-built "MAR-paired (secondary)" arm).

The question: does a subject's ROBOT-conversation brain activity look like their own
HUMAN-conversation brain activity? Marseille is the only corpus that can ask this --
all 25 subjects did both conditions (~12 runs each).

Two split files, both over the `marseille_paired` union tree:

  marseille_paired_h2h_5fold.json   train = human, test = held-out HUMAN runs
  marseille_paired_h2r_5fold.json   train = human, test = the same subjects' ROBOT runs

`train` and `validation` are IDENTICAL between the two files, fold for fold. That is
the whole point: the two runs train the same model on the same data and differ only in
what they are scored on, so the human-vs-robot difference cannot come from anything
else. (Training is duplicated rather than reusing one checkpoint via --eval-only,
because a duplicate 5-fold train is ~15 min and needs no clever split-override wiring
to get wrong.)

NOT leave-subject-out, deliberately. Every subject appears in train AND test, so the
model uses each subject's own trained readout row instead of the generic "unseen
subject" fallback that every zero-shot row in this project falls back to. That removes
both the generic-readout bottleneck and between-subject topology differences, at the
cost of no longer measuring generalisation to new people -- which is not what this
arm is for. Robot runs are never in training in either file, so there is no leakage
into the h2r test regardless of fold.

Folds partition RUNS within each subject (5 groups per subject per condition), so each
run is scored exactly once across the 5 folds, matching how the LOSO splits behave.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

TREE = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/datasets_clean/marseille_paired")
OUT_DIR = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
SEED = 2026          # project-wide seed, same as build_tribehri_splits.py
N_FOLDS = 5
N_VALIDATION = 8     # matches splits.validation_runs in tribehri.yaml


def is_human(stem: str) -> bool:
    """Marseille encodes condition in the stem: odd conv- = human, even = robot."""
    conv = int(stem.rsplit("conv-", 1)[1])
    return conv % 2 == 1


def chunk(items: list[str], n: int, offset: int) -> list[list[str]]:
    """Split into n near-equal groups, rotated by `offset`.

    A subject with 12 runs splits 3/3/2/2/2. Without the rotation every subject's
    larger groups land in the same folds, so fold 0 ends up ~50% bigger than fold 4
    (measured: test 74/74/50/50/49, train 215..240). Rotating the assignment by a
    per-subject offset spreads the remainder across folds instead.
    """
    groups: list[list[str]] = [[] for _ in range(n)]
    for i in range(n):
        groups[(i + offset) % n] = items[i::n]
    return groups


def main() -> None:
    rng = random.Random(SEED)

    human: dict[str, list[str]] = {}
    robot: dict[str, list[str]] = {}
    for sub_dir in sorted(TREE.glob("sub-*")):
        stems = sorted(p.name.removesuffix("_brain.parquet") for p in (sub_dir / "brain").glob("*.parquet"))
        human[sub_dir.name] = [s for s in stems if is_human(s)]
        robot[sub_dir.name] = [s for s in stems if not is_human(s)]

    subjects = sorted(human)
    groups_h, groups_r = {}, {}
    for idx, sub in enumerate(subjects):
        h, r = human[sub][:], robot[sub][:]
        rng.shuffle(h)
        rng.shuffle(r)
        groups_h[sub] = chunk(h, N_FOLDS, idx % N_FOLDS)
        groups_r[sub] = chunk(r, N_FOLDS, idx % N_FOLDS)

    folds_h2h, folds_h2r = [], []
    for fold in range(N_FOLDS):
        test_human = sorted(s for sub in subjects for s in groups_h[sub][fold])
        test_robot = sorted(s for sub in subjects for s in groups_r[sub][fold])
        pool = sorted(s for sub in subjects for g in range(N_FOLDS) if g != fold for s in groups_h[sub][g])
        validation = sorted(rng.sample(pool, N_VALIDATION))
        train = sorted(set(pool) - set(validation))
        # train/validation identical in both files; only `test` differs.
        folds_h2h.append({"fold": fold, "train": train, "validation": validation, "test": test_human})
        folds_h2r.append({"fold": fold, "train": train, "validation": validation, "test": test_robot})

    def write(name: str, folds: list[dict], eval_condition: str, desc: str) -> None:
        payload = {
            "schema_version": 1,
            "dataset": name.removesuffix("_5fold"),
            "strategy": "within_subject_paired",
            "eval_condition": eval_condition,
            "description": desc,
            "seed": SEED,
            "n_folds": N_FOLDS,
            "n_validation_runs": N_VALIDATION,
            "n_subjects": len(subjects),
            "n_runs": sum(len(f["test"]) for f in folds),
            "folds": folds,
        }
        payload["split_hash"] = hashlib.sha1(
            json.dumps(folds, sort_keys=True).encode()
        ).hexdigest()[:16]
        path = OUT_DIR / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"written: {path}")
        for f in folds:
            print(f"  fold {f['fold']}: train {len(f['train'])} val {len(f['validation'])} test {len(f['test'])}")

    write("marseille_paired_h2h_5fold", folds_h2h, "human",
          "Within-subject Marseille: train on subjects' human conversations, test on their "
          "HELD-OUT human conversations. The matched control for the h2r file.")
    write("marseille_paired_h2r_5fold", folds_h2r, "robot",
          "Within-subject Marseille: train on subjects' human conversations, test on the SAME "
          "subjects' ROBOT conversations. train/validation identical to the h2h file fold-for-fold.")

    # --- Reverse direction, added 2026-09-07 to complete the 2x2 -------------------
    # Exact mirror of the above with the conditions swapped: train on ROBOT runs, test on
    # held-out ROBOT runs (r2r) and on the same subjects' HUMAN runs (r2h).
    #
    # Why the 2x2 rather than just the h2* row: it separates two explanations of the h2h->h2r
    # drop that the single row cannot. If the deficit lives in the TEST data (robot runs carry
    # weaker/noisier task-locked signal) the COLUMN should govern -- both test-human cells high,
    # both test-robot cells low. If it is representational (robot conversation engages partly
    # different processes) the DIAGONAL should govern -- matched train/test beats mismatched.
    #
    # These rng draws come AFTER every human-side draw above, so folds_h2h/folds_h2r and their
    # split_hash values are unchanged (verified against the pre-existing files before rerunning).
    folds_r2r, folds_r2h = [], []
    for fold in range(N_FOLDS):
        test_robot = sorted(s for sub in subjects for s in groups_r[sub][fold])
        test_human = sorted(s for sub in subjects for s in groups_h[sub][fold])
        pool = sorted(s for sub in subjects for g in range(N_FOLDS) if g != fold for s in groups_r[sub][g])
        validation = sorted(rng.sample(pool, N_VALIDATION))
        train = sorted(set(pool) - set(validation))
        folds_r2r.append({"fold": fold, "train": train, "validation": validation, "test": test_robot})
        folds_r2h.append({"fold": fold, "train": train, "validation": validation, "test": test_human})

    write("marseille_paired_r2r_5fold", folds_r2r, "robot",
          "Within-subject Marseille: train on subjects' ROBOT conversations, test on their "
          "HELD-OUT robot conversations. The matched control for the r2h file.")
    write("marseille_paired_r2h_5fold", folds_r2h, "human",
          "Within-subject Marseille: train on subjects' ROBOT conversations, test on the SAME "
          "subjects' HUMAN conversations. train/validation identical to the r2r file.")

    # --- Pooled row, added 2026-09-07: train on BOTH conditions -------------------
    # b2h / b2r: train on every run of both conditions except fold i of either, then test on
    # fold i's HUMAN runs (b2h) or fold i's ROBOT runs (b2r). Test sets are the SAME runs the
    # h2h and h2r arms scored, so the pooled row drops straight into the grid.
    #
    # CONFOUND, deliberately left in and controlled separately: pooled training is ~458 runs
    # against ~230 for every single-condition arm. So a gain here is "both conditions" AND
    # "twice the data" together. The volume-matched variant (subsample the pool to 230,
    # half from each condition) is what isolates composition from volume; it is not built here.
    folds_b2h, folds_b2r = [], []
    for fold in range(N_FOLDS):
        test_human = sorted(s for sub in subjects for s in groups_h[sub][fold])
        test_robot = sorted(s for sub in subjects for s in groups_r[sub][fold])
        pool = sorted(s for sub in subjects for g in range(N_FOLDS) if g != fold
                      for s in list(groups_h[sub][g]) + list(groups_r[sub][g]))
        validation = sorted(rng.sample(pool, N_VALIDATION))
        train = sorted(set(pool) - set(validation))
        folds_b2h.append({"fold": fold, "train": train, "validation": validation, "test": test_human})
        folds_b2r.append({"fold": fold, "train": train, "validation": validation, "test": test_robot})

    write("marseille_paired_b2h_5fold", folds_b2h, "human",
          "Within-subject Marseille: train on BOTH conditions, test on held-out HUMAN runs. "
          "Same test runs as the h2h arm; ~2x the training data of the single-condition arms.")
    write("marseille_paired_b2r_5fold", folds_b2r, "robot",
          "Within-subject Marseille: train on BOTH conditions, test on held-out ROBOT runs. "
          "Same test runs as the h2r arm; train/validation identical to the b2h file.")

    for a, b in zip(folds_b2h, folds_b2r):
        assert a["train"] == b["train"] and a["validation"] == b["validation"], "b2* train/val diverged"
    for f_b, f_h, f_r in zip(folds_b2h, folds_b2r, folds_h2h):
        seen = set(f_b["train"]) | set(f_b["validation"])
        assert not (seen & set(f_b["test"])), "b2h test leaked into pooled training"
        assert not (seen & set(f_h["test"])), "b2r test leaked into pooled training"
    assert folds_b2h[0]["test"] == folds_h2h[0]["test"], "b2h test != h2h test"
    assert folds_b2r[0]["test"] == folds_h2r[0]["test"], "b2r test != h2r test"
    print("\nb2* checks OK: pooled training, no leakage, test sets identical to the h2* arms")

    for a, b in zip(folds_r2r, folds_r2h):
        assert a["train"] == b["train"] and a["validation"] == b["validation"], "r2* train/val diverged"
    r_train = {s for f in folds_r2r for s in f["train"]} | {s for f in folds_r2r for s in f["validation"]}
    assert all(not is_human(s) for s in r_train), "human run in robot training"
    assert not (r_train & {s for f in folds_r2h for s in f["test"]}), "test leaked into training"
    print("\nr2* checks OK: robot-only training, no leakage into the human test set")

    # The invariant that makes the comparison valid, asserted rather than assumed.
    for a, b in zip(folds_h2h, folds_h2r):
        assert a["train"] == b["train"] and a["validation"] == b["validation"], "train/val diverged"
    all_train = {s for f in folds_h2r for s in f["train"]} | {s for f in folds_h2r for s in f["validation"]}
    all_robot_test = {s for f in folds_h2r for s in f["test"]}
    assert not (all_train & all_robot_test), "robot test runs leaked into training"
    assert all(is_human(s) for s in all_train), "non-human run in training"
    assert all(not is_human(s) for s in all_robot_test), "non-robot run in h2r test"
    print(f"\nchecks OK: train/val identical across files; {len(all_robot_test)} robot test runs, none in training")


if __name__ == "__main__":
    main()
