#!/usr/bin/env python
"""Build the cohort-matched mixed arms (x2h / x2r) that remove the volume confound from
the "train both" row of the Marseille LOSO grid (grid 2).

Why this control differs from grid 1's. In the LOSO grid the pooled arm's extra volume
is extra PEOPLE, not extra runs per person -- runs/subject is 11.1 pooled vs 11.2 pure,
while subject count is 19-21 vs 10-11, because the HH'/HR' groups are disjoint and
pooling unions them. Grid 1's pooled arm instead doubled runs-per-subject (18.6 vs 9.2),
since there every subject contributed both conditions.

So here the matched arm halves the COHORT and keeps every selected subject's full run
set, which holds runs, subjects AND runs-per-subject roughly constant and varies only
the composition of the participant pool:

    pure HH        ~112 runs, 10 subjects, 11.2 each   all HH'
    matched mixed  ~100 runs,  9 subjects, ~11 each    half HH' + half HR'
    pooled          211 runs, 19 subjects, 11.1 each   all HH' + all HR'

That poses a sharper question than grid 1's run-thinning did: at a fixed participant
budget, is it better to scan everyone in one condition or split the cohort across two?

floor() on both groups is deliberate -- it leaves the matched arm at or below BOTH pure
arms in run count (~100 vs 112 and 99), so a mixed win cannot be attributed to more data.

Every training subject here contributes exactly one condition (HH' subjects give human
runs, HR' subjects robot runs), which is what makes cohort-halving well defined.
LOSO is preserved: selected subjects are drawn only from the pooled split's training
subjects, never from its held_out_subjects, and test sets are taken unchanged.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
SEED = 2026
N_VALIDATION = 8   # matches the pure arms, rather than the pooled arm's 16


def is_human(stem: str) -> bool:
    return int(stem.rsplit("conv-", 1)[1]) % 2 == 1


def main() -> None:
    b2h = json.loads((SPLITS / "marseille_pooled_b2h_5fold.json").read_text())
    b2r = json.loads((SPLITS / "marseille_pooled_b2r_5fold.json").read_text())

    rng = random.Random(SEED)
    folds_h, folds_r = [], []
    for fold in range(5):
        a = next(f for f in b2h["folds"] if int(f["fold"]) == fold)
        b = next(f for f in b2r["folds"] if int(f["fold"]) == fold)
        assert a["train"] == b["train"] and a["validation"] == b["validation"]
        held = set(a["held_out_subjects"])

        # Every training/validation subject is single-condition here; group them by condition.
        runs_by_sub: dict[str, list[str]] = defaultdict(list)
        for r in a["train"] + a["validation"]:
            runs_by_sub[r.split("_", 1)[0]].append(r)
        assert not (set(runs_by_sub) & held), f"fold {fold}: held-out subject in train pool"
        groups: dict[bool, list[str]] = {True: [], False: []}
        for sub, runs in runs_by_sub.items():
            conds = {is_human(r) for r in runs}
            assert len(conds) == 1, f"fold {fold}: {sub} is not single-condition"
            groups[conds.pop()].append(sub)

        selected = []
        for cond in (True, False):
            subs = sorted(groups[cond])
            rng.shuffle(subs)
            selected.extend(subs[: len(subs) // 2])
        selected = set(selected)

        pool = sorted(r for s in selected for r in runs_by_sub[s])
        ph = [r for r in pool if is_human(r)]
        pr = [r for r in pool if not is_human(r)]
        rng.shuffle(ph); rng.shuffle(pr)
        validation = sorted(ph[: N_VALIDATION // 2] + pr[: N_VALIDATION // 2])
        train = sorted(set(pool) - set(validation))

        assert not (set(train) & set(a["test"])) and not (set(train) & set(b["test"])), f"fold {fold}: test leak"
        assert not (set(train) & set(validation)), f"fold {fold}: val overlap"
        assert any(is_human(r) for r in train) and any(not is_human(r) for r in train), f"fold {fold}: one condition missing"

        common = dict(fold=fold, held_out_subjects=sorted(held), train=train, validation=validation)
        folds_h.append({**common, "test": a["test"]})
        folds_r.append({**common, "test": b["test"]})

    def write(name: str, folds: list[dict], cond: str, desc: str) -> None:
        payload = {
            "schema_version": 1,
            "dataset": name.removesuffix("_5fold"),
            "strategy": "leave_subject_out_cohort_matched_mixed",
            "eval_condition": cond,
            "description": desc,
            "seed": SEED,
            "n_folds": 5,
            "n_validation_runs": N_VALIDATION,
            "n_subjects": len({r.split("_", 1)[0] for f in folds for k in ("train", "validation", "test") for r in f[k]}),
            "n_runs": sum(len(f["test"]) for f in folds),
            "folds": folds,
        }
        payload["split_hash"] = hashlib.sha1(json.dumps(folds, sort_keys=True).encode()).hexdigest()[:16]
        (SPLITS / f"{name}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"written: {name}.json  hash={payload['split_hash']}")
        for f in folds:
            nsub = len({r.split("_", 1)[0] for r in f["train"]})
            nh = sum(1 for r in f["train"] if is_human(r))
            hs = len({r.split("_", 1)[0] for r in f["train"] if is_human(r)})
            print(f"  fold {f['fold']}: train={len(f['train'])} ({nh}H/{len(f['train'])-nh}R) "
                  f"subj={nsub} ({hs}HH'/{nsub-hs}HR') {len(f['train'])/nsub:.1f} runs/subj "
                  f"val={len(f['validation'])} test={len(f['test'])}")

    write("marseille_loso_x2h_5fold", folds_h, "human",
          "Cohort-matched mixed LOSO training (half the HH' subjects + half the HR' subjects, "
          "all their runs), test on held-out HH' human runs. Same test folds as the grid-2 "
          "train-HH cell.")
    write("marseille_loso_x2r_5fold", folds_r, "robot",
          "Cohort-matched mixed LOSO training, test on held-out HR' robot runs. train/validation "
          "identical to the x2h file fold-for-fold.")
    for a, b in zip(folds_h, folds_r):
        assert a["train"] == b["train"] and a["validation"] == b["validation"]
    print("\nchecks OK: LOSO preserved, single-condition subjects, no test/val leakage, both conditions in train")


if __name__ == "__main__":
    main()
