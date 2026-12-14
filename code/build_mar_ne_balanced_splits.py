#!/usr/bin/env python
"""Corpus-balanced companion to the MAR+NE pooled row.

The problem it controls for. `_mask_loss` averages over valid TRs, not runs, and Marseille
runs are 60 TRs against NeuroEngage's 600. So the unbalanced MAR+NE training set is 83%
Marseille by run but only **33% Marseille by gradient** -- NeuroEngage outvotes it two to
one. A null cross-corpus gain for the Marseille columns is therefore ambiguous between
"pooling does not help Marseille" and "Marseille was outvoted in its own training set".

The fix. Halve NeuroEngage's contribution, per subject and per condition, exactly as
build_marseille_volmatched_mixed_splits.py halves the pooled Marseille arm:

    for each NE subject: keep ceil(n/2) of their runs in the fold's training set

92 NE training runs -> 46, i.e. 27,600 TRs against Marseille's 27,480 -- a 50.1/49.9 split
by the unit the loss actually weights. Marseille's 458 runs are untouched, and `validation`
and `test` are taken UNCHANGED from the unbalanced arm, so this differs from it in exactly
one respect.

WHAT THIS ARM IS AND IS NOT FOR. The **Marseille** columns are the point: they answer the
outvoting question directly. The **NeuroEngage** columns are not comparable to the
unbalanced arm's, because halving also halves each tested NE subject's own training runs
(2 -> 1), which degrades their personalised readout for a reason that has nothing to do
with corpus balance. Read the NE columns here only against each other, never against the
unbalanced row. Ceil rather than floor is used precisely so no tested subject drops to zero
own-runs; the assertions below enforce that.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import random
from pathlib import Path

SPLITS = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/splits")
SEED = 2026
N_FOLDS = 5
COLUMNS = ["marhh", "marhr", "nehh", "nehr"]


def write(name: str, folds: list[dict], description: str) -> None:
    subjects = sorted({r.split("_")[0] for f in folds for part in f.values()
                       if isinstance(part, list) for r in part})
    manifest = {
        "schema_version": 1, "dataset": "mar_ne_pooled",
        "strategy": "cross_corpus_pooled_run_kfold_loro_corpus_balanced",
        "seed": SEED, "n_folds": N_FOLDS,
        "n_validation_runs": len(folds[0]["validation"]),
        "n_runs": len({r for f in folds for r in f["test"]}),
        "n_subjects": len(subjects), "description": description, "folds": folds,
    }
    manifest["split_hash"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    (SPLITS / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    mar = sum(1 for r in folds[0]["train"] if r.startswith("mar-"))
    ne = len(folds[0]["train"]) - mar
    print(f"{name:38s} train={len(folds[0]['train'])} (mar {mar} + ne {ne})  "
          f"test/fold={[len(f['test']) for f in folds]}  hash={manifest['split_hash']}")


def main() -> None:
    rng = random.Random(SEED + 3)
    source = {c: json.loads((SPLITS / f"mar_ne_pooled_b2{c}_5fold.json").read_text())["folds"]
              for c in COLUMNS}

    out: dict[str, list[dict]] = {c: [] for c in COLUMNS}
    for fold in range(N_FOLDS):
        base = source["marhh"][fold]
        mar_train = [r for r in base["train"] if r.startswith("mar-")]
        ne_train = [r for r in base["train"] if r.startswith("ne-")]

        by_subject: dict[str, list[str]] = collections.defaultdict(list)
        for r in ne_train:
            by_subject[r.split("_")[0]].append(r)
        kept: list[str] = []
        for subject in sorted(by_subject):
            runs = sorted(by_subject[subject])
            rng.shuffle(runs)
            kept += runs[: math.ceil(len(runs) / 2)]   # ceil -> never drops a subject to zero
        train = sorted(mar_train + kept)

        for c in COLUMNS:
            src = source[c][fold]
            out[c].append({"fold": fold, "train": train,
                           "validation": src["validation"], "test": src["test"]})

    labels = {"marhh": "Marseille HUMAN", "marhr": "Marseille ROBOT",
              "nehh": "NeuroEngage HH", "nehr": "NeuroEngage HR"}
    for c in COLUMNS:
        write(f"mar_ne_balanced_b2{c}_5fold", out[c],
              f"Corpus-balanced MAR+NE training (NE halved per subject to ~50/50 by valid TRs); "
              f"test = held-out {labels[c]} runs, identical to the unbalanced arm's.")

    # --- invariants ---
    TR = {"mar-": 60, "ne-": 600}
    for fold in range(N_FOLDS):
        tr = out["marhh"][fold]["train"]
        mar_tr = sum(TR["mar-"] for r in tr if r.startswith("mar-"))
        ne_tr = sum(TR["ne-"] for r in tr if r.startswith("ne-"))
        share = mar_tr / (mar_tr + ne_tr)
        assert 0.45 <= share <= 0.55, f"fold {fold}: Marseille is {share:.1%} of TRs, not balanced"
        if fold == 0:
            print(f"\nfold 0 balance by valid TRs: Marseille {mar_tr:,} ({share:.1%})  "
                  f"NeuroEngage {ne_tr:,} ({1-share:.1%})")
    for c in COLUMNS:
        for f_new, f_old in zip(out[c], source[c]):
            assert f_new["test"] == f_old["test"], f"{c}: test set must match the unbalanced arm"
            assert f_new["validation"] == f_old["validation"], f"{c}: validation must match"
            leak = (set(f_new["train"]) | set(f_new["validation"])) & set(f_new["test"])
            assert not leak, f"{c}: test leaked into training"
            assert set(f_new["train"]) <= set(f_old["train"]), f"{c}: training must be a subset"
    for c in COLUMNS:
        for f in out[c]:
            for subject in {r.split("_")[0] for r in f["test"]}:
                assert any(r.split("_")[0] == subject for r in f["train"]), \
                    f"{subject} tested with no own runs in training"
    ref = sorted({r.split("_")[0] for part in ("train", "validation", "test") for r in out["marhh"][0][part]})
    for c in COLUMNS:
        for f in out[c]:
            got = sorted({r.split("_")[0] for part in ("train", "validation", "test") for r in f[part]})
            assert got == ref, f"{c}: subject index differs -- one checkpoint would not be reusable"
    print(f"checks OK: balanced by TRs, test/validation identical to the unbalanced arm, training a "
          f"strict subset, every tested subject retains own runs, subject index constant ({len(ref)} subjects)")


if __name__ == "__main__":
    main()
