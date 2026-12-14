#!/usr/bin/env python
"""Build the volume-matched MIXED arms (m2h / m2r) that remove the training-volume
confound from the "train on both" row of the Marseille within-subject grid.

The problem. Pooled training uses 466 runs per fold against 230 (pure human) and 228
(pure robot) -- exactly 2x. So "train both > train either" could be data quantity
rather than any benefit of mixing conditions. And it cannot be fixed by scaling the
pure arms UP: Marseille holds only 297 human and 295 robot runs, so a 466-run
pure-condition training set does not exist at any price. The only available fix is to
scale the pooled arm DOWN.

Construction. Start from marseille_paired_b2*'s 466-run training set (which already
excludes BOTH conditions' held-out group-i runs, hence 592 - 59 - 59 - 8 = 466) and
keep half of it, sampled per subject AND per condition:

    for each subject: keep floor(nH/2) of their human train runs
                      keep floor(nR/2) of their robot train runs

Stratifying per subject matters because the readout is personalized -- a flat random
draw of 230-from-466 could leave a subject with two runs and a badly-trained row.
Half-and-half per subject keeps every person's contribution equal to the pure arms
(~9.2 runs each), so runs-per-subject is matched as well as the total.

`validation` and `test` are taken UNCHANGED from the b2* files. That is deliberate:
it makes m2* differ from b2* in exactly one respect, training volume, and it keeps
validation at 8 runs, the same size the pure arms use.

The result supports two clean contrasts from one arm:

    m2h vs b2h   same composition (50/50), same val/test, HALF the volume
                 -> isolates VOLUME
    m2h vs h2h   same volume (~229 vs 230), same val size, same test
                 -> isolates COMPOSITION

Interpretation: if m2* holds up against the pure arms, mixing genuinely helps at a
fixed budget. If m2* falls back to the pure arms' level, the pooled row's advantage
was volume. If m2* drops BELOW the matched pure arm, mixing actively interferes.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
SEED = 2026


def is_human(stem: str) -> bool:
    return int(stem.rsplit("conv-", 1)[1]) % 2 == 1


def main() -> None:
    b2h = json.loads((SPLITS / "marseille_paired_b2h_5fold.json").read_text())
    b2r = json.loads((SPLITS / "marseille_paired_b2r_5fold.json").read_text())
    pure_h = json.loads((SPLITS / "marseille_paired_h2h_5fold.json").read_text())
    pure_r = json.loads((SPLITS / "marseille_paired_r2r_5fold.json").read_text())

    rng = random.Random(SEED)
    folds_h, folds_r = [], []
    for fold in range(5):
        a = next(f for f in b2h["folds"] if int(f["fold"]) == fold)
        b = next(f for f in b2r["folds"] if int(f["fold"]) == fold)
        assert a["train"] == b["train"] and a["validation"] == b["validation"], "b2* pair diverged"

        by: dict[tuple[str, bool], list[str]] = defaultdict(list)
        for r in a["train"]:
            by[(r.split("_", 1)[0], is_human(r))].append(r)
        train = []
        for key in sorted(by):
            runs = sorted(by[key])
            rng.shuffle(runs)
            train.extend(runs[: len(runs) // 2])
        train = sorted(train)

        # Invariants: no test leakage in either direction, still both conditions present.
        ph = next(f for f in pure_h["folds"] if int(f["fold"]) == fold)
        pr = next(f for f in pure_r["folds"] if int(f["fold"]) == fold)
        assert not (set(train) & set(ph["test"])), f"fold {fold}: human test leaked"
        assert not (set(train) & set(pr["test"])), f"fold {fold}: robot test leaked"
        assert not (set(train) & set(a["validation"])), f"fold {fold}: val leaked"
        nH = sum(1 for r in train if is_human(r))
        assert nH and (len(train) - nH), f"fold {fold}: one condition missing"

        # No held_out_subjects key: this design holds out RUNS, not subjects (all 25
        # subjects appear in train and test), matching the h2*/r2*/b2* files.
        common = dict(fold=fold, train=train, validation=a["validation"])
        folds_h.append({**common, "test": a["test"]})
        folds_r.append({**common, "test": b["test"]})

    def write(name: str, folds: list[dict], cond: str, desc: str) -> None:
        payload = {
            "schema_version": 1,
            "dataset": name.removesuffix("_5fold"),
            "strategy": "within_subject_paired_volume_matched_mixed",
            "eval_condition": cond,
            "description": desc,
            "seed": SEED,
            "n_folds": 5,
            "n_validation_runs": len(folds[0]["validation"]),
            "n_subjects": len({r.split("_", 1)[0] for f in folds for k in ("train", "validation", "test") for r in f[k]}),
            "n_runs": sum(len(f["test"]) for f in folds),
            "folds": folds,
        }
        payload["split_hash"] = hashlib.sha1(json.dumps(folds, sort_keys=True).encode()).hexdigest()[:16]
        (SPLITS / f"{name}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"written: {name}.json  hash={payload['split_hash']}")
        for f in folds:
            nH = sum(1 for r in f["train"] if is_human(r))
            nsub = len({r.split("_", 1)[0] for r in f["train"]})
            print(f"  fold {f['fold']}: train={len(f['train'])} ({nH}H/{len(f['train'])-nH}R, "
                  f"{len(f['train'])/nsub:.1f} runs/subj) val={len(f['validation'])} test={len(f['test'])}")

    write("marseille_paired_m2h_5fold", folds_h, "human",
          "Volume-matched 50/50 mixed training, test on held-out HUMAN runs. Half of b2h's "
          "training set, sampled per subject and per condition; validation and test unchanged "
          "from b2h.")
    write("marseille_paired_m2r_5fold", folds_r, "robot",
          "Volume-matched 50/50 mixed training, test on held-out ROBOT runs. Identical "
          "train/validation to m2h fold-for-fold.")
    for a, b in zip(folds_h, folds_r):
        assert a["train"] == b["train"] and a["validation"] == b["validation"]
    print("\nchecks OK: no test/val leakage, both conditions present, train/val identical across the pair")


if __name__ == "__main__":
    main()
