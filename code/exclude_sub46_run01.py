"""Remove `sub-46_run-01` from the splits and the clean trees.

That run is a half-length recording padded to the corpus-uniform n_time=1200 in all four
input modalities, against a full-length BOLD run -- so half its brain data was trained and
scored against constant padding.  It was never excluded.

Two deliberate choices, both worth knowing before changing this.

**Surgical, not rebuilt.**  The obvious approach is to drop the run from `datasets_clean` and
re-run `build_splits`, which is how these files are normally made.  That is rejected here: the
fold assignment is subject-balanced and seeded, so regenerating would reshuffle OTHER subjects
between folds, and the before/after comparison would then confound "the padded run is gone"
with "everyone moved folds".  Removing the run from the existing folds in place changes exactly
one thing, which is what makes the retrained numbers readable as the effect of the fix.

**The hash is recomputed, not left stale.**  `split_hash` is written by `splits.py` and never
verified at load time (it has exactly two references, both write-side), so a stale hash would
not fail anything -- it would just quietly stop describing the file.  Recomputed with the same
function so the field keeps meaning what it says.

The run's symlinks are moved to `excluded_holding/` rather than deleted, so this is reversible,
and so the trees and the splits agree afterwards -- a run present in the tree but in no split
is exactly the kind of latent trap this project keeps paying for.

    python code/exclude_sub46_run01.py --dry-run
    python code/exclude_sub46_run01.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr")
TRIBEHRI = ROOT / "TribeHRI"
SPLITS = TRIBEHRI / "splits"
CLEAN = ROOT / "datasets_clean"
HOLDING = ROOT / "excluded_holding"

# The run as each tree spells it. mar_ne_pooled prefixes subject ids per corpus so that two
# different people called sub-01 cannot merge into one readout row.
RUN_IDS = {"sub-46_run-01", "ne-sub-46_run-01"}
TREES = {
    "neuroengage_robot": ("sub-46", "sub-46_run-01"),
    "neuroengage_pooled": ("sub-46", "sub-46_run-01"),
    "mar_ne_pooled": ("ne-sub-46", "ne-sub-46_run-01"),
}
PARTS = ("train", "validation", "test")


def hash_manifest(manifest: dict) -> str:
    """Byte-for-byte the estimator in dialog2brain/splits.py, minus the hash field itself."""
    payload = {k: v for k, v in manifest.items() if k != "split_hash"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def tested_and_all(manifest: dict) -> tuple[list[str], set[str]]:
    tested = [r for fold in manifest["folds"] for r in fold.get("test", [])]
    every = {r for fold in manifest["folds"] for part in PARTS for r in fold.get(part, [])}
    return tested, every


def edit_split(path: Path) -> dict | None:
    raw = path.read_text()
    # Cheap substring test first. It skips the 90% of split files this run never touches, and
    # it skips them BEFORE the schema assumption below -- `marseille_subject_group_split.json`
    # is a subject partition with no `folds` key at all, and is Marseille besides.
    if not any(run_id in raw for run_id in RUN_IDS):
        return None
    manifest = json.loads(raw)
    if "folds" not in manifest:
        raise AssertionError(f"{path.name} mentions the run but has no folds key")

    # "Every run is tested exactly once" holds for the plain k-fold arms but NOT for the
    # cross-corpus pooled ones, where the other corpus's runs are training-only by design
    # (mar_ne_balanced_b2marhh tests only MAR-HH runs and trains on 424 it never tests).
    # So record whether the invariant held BEFORE the edit and re-check only if it did --
    # the job here is to preserve whatever property the file had, not to impose one it never
    # satisfied.
    before_tested, before_all = tested_and_all(manifest)
    covers_all = set(before_tested) == before_all

    removed = {part: 0 for part in PARTS}
    for fold in manifest["folds"]:
        for part in PARTS:
            if part not in fold:
                continue
            before = len(fold[part])
            fold[part] = [r for r in fold[part] if r not in RUN_IDS]
            removed[part] += before - len(fold[part])
    if sum(removed.values()) == 0:
        return None

    # Invariants the original builder asserts, re-asserted here because this file is now
    # hand-made: no run may sit in two partitions of a fold, and every remaining run must
    # still be tested exactly once across the folds.
    for fold in manifest["folds"]:
        sets = {part: set(fold.get(part, [])) for part in PARTS}
        for a in PARTS:
            for b in PARTS:
                if a < b and sets[a] & sets[b]:
                    raise AssertionError(f"{path.name} fold {fold['fold']}: {a}/{b} overlap")

    tested, all_runs = tested_and_all(manifest)
    if len(tested) != len(set(tested)):
        raise AssertionError(f"{path.name}: a run is tested in more than one fold")
    if covers_all and set(tested) != all_runs:
        raise AssertionError(
            f"{path.name}: every run was tested before the edit but "
            f"{len(all_runs - set(tested))} are not now"
        )

    manifest["n_runs"] = len(all_runs)
    manifest["n_subjects"] = len({r.rsplit("_run-", 1)[0] for r in all_runs})
    manifest["split_hash"] = hash_manifest(manifest)
    return {"manifest": manifest, "removed": removed, "n_runs": len(all_runs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = SPLITS.parent / f"splits_backup_presub46_{stamp}"

    print("=== split files ===")
    edits = {}
    for path in sorted(SPLITS.glob("*.json")):
        result = edit_split(path)
        if result is None:
            continue
        edits[path] = result
        r = result["removed"]
        print(f"  {path.name:44s} -{r['train']} train  -{r['validation']} val  "
              f"-{r['test']} test   n_runs -> {result['n_runs']}")
    print(f"  {len(edits)} split files affected")

    print("\n=== clean-tree symlinks ===")
    moves = []
    for tree, (subject, run_id) in TREES.items():
        base = CLEAN / tree / subject
        if not base.exists():
            print(f"  ! missing {base}")
            continue
        for path in sorted(base.glob(f"*/{run_id}_*.parquet")):
            moves.append((path, HOLDING / f"sub46_run01_{stamp}" / tree / path.parent.name / path.name))
    for src, _ in moves:
        print(f"  {src.relative_to(CLEAN)}")
    print(f"  {len(moves)} symlinks")

    if args.dry_run:
        print("\ndry run -- nothing written")
        return

    backup.mkdir(parents=True, exist_ok=False)
    for path in edits:
        shutil.copy2(path, backup / path.name)
    print(f"\nbacked up {len(edits)} split files to {backup}")

    for path, result in edits.items():
        path.write_text(json.dumps(result["manifest"], indent=2) + "\n")
    print(f"rewrote {len(edits)} split files")

    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        # The trees are symlinks; copy the link itself, never what it points at.
        shutil.move(str(src), str(dst))
    print(f"moved {len(moves)} symlinks to {HOLDING / f'sub46_run01_{stamp}'}")

    leftovers = [p for tree, (subject, run_id) in TREES.items()
                 for p in (CLEAN / tree / subject).glob(f"*/{run_id}_*.parquet")]
    if leftovers:
        raise AssertionError(f"{len(leftovers)} files still present: {leftovers[:3]}")
    print("verified: the run is absent from every clean tree")


if __name__ == "__main__":
    main()
