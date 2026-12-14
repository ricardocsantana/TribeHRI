#!/usr/bin/env python
"""Point Grid 2's three un-trained MAR+NE columns at the one arm that was actually trained.

`mar_ne_b2marhh` is the only MAR+NE row that trains. The other three columns
(`mar_ne_b2marhr`, `mar_ne_b2nehh`, `mar_ne_b2nehr`) score the SAME model on different
held-out runs, so this symlinks each of their fold directories' `best.ckpt` at the
trained one and they are then run with `--eval-only`.

This is sound because the four splits share `train` and `validation` fold-for-fold and
train+validation alone already spans all 70 subjects in every fold -- so
`tribe_finetune.run_condition`'s subject index (`sorted({run.key.subject})` over
train+validation+test) is byte-identical across the four columns, and the checkpoint's
per-subject readout rows line up row-for-row. That invariant is asserted here rather than
trusted: if a future split edit breaks it, this refuses to link instead of silently
scoring every subject through the wrong person's readout row.

Saves 15 redundant 80 GB training jobs and ~200 GB of duplicate checkpoints (~13 GB each,
71-row predictor) for what would be bit-identical models.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI")
FINETUNE = ROOT / "outputs" / "tribe_finetune"
SPLITS = ROOT / "splits"

SOURCE = __import__("os").environ.get("SRC","mar_ne_b2marhh")
import os as _os
_P = _os.environ.get("PREFIX","mar_ne_b2"); _S = _os.environ.get("SPLIT_PREFIX","mar_ne_pooled_b2")
TARGETS = {f"{_P}{c}": f"{_S}{c}_5fold" for c in ("marhr","nehh","nehr")}
SOURCE_SPLIT = __import__("os").environ.get("SRC_SPLIT","mar_ne_pooled_b2marhh_5fold")
N_FOLDS = 5


def subject_index(split_name: str, fold: int) -> list[str]:
    folds = json.loads((SPLITS / f"{split_name}.json").read_text())["folds"]
    entry = next(f for f in folds if f["fold"] == fold)
    return sorted({run.split("_")[0] for part in ("train", "validation", "test") for run in entry[part]})


def main() -> None:
    for fold in range(N_FOLDS):
        reference = subject_index(SOURCE_SPLIT, fold)
        for target, split_name in TARGETS.items():
            index = subject_index(split_name, fold)
            if index != reference:
                raise SystemExit(
                    f"REFUSING TO LINK: {target} fold-{fold} has a different subject index "
                    f"({len(index)} vs {len(reference)} subjects). The checkpoint's readout rows "
                    f"would not line up. Train this column instead of linking it."
                )
    print(f"subject index identical across {SOURCE} and all {len(TARGETS)} targets, "
          f"all {N_FOLDS} folds ({len(subject_index(SOURCE_SPLIT, 0))} subjects)")

    linked = 0
    for fold in range(N_FOLDS):
        source = FINETUNE / SOURCE / f"fold-{fold}" / "best.ckpt"
        if not source.exists():
            raise SystemExit(f"MISSING: {source} -- has the {SOURCE} array finished?")
        for target in TARGETS:
            directory = FINETUNE / target / f"fold-{fold}"
            directory.mkdir(parents=True, exist_ok=True)
            link = directory / "best.ckpt"
            if link.is_symlink() or link.exists():
                if link.is_symlink() and link.resolve() == source.resolve():
                    continue
                raise SystemExit(f"REFUSING TO OVERWRITE a real file at {link}")
            link.symlink_to(source)
            linked += 1
    print(f"linked {linked} checkpoints -> {SOURCE}")
    print("\nNow submit the eval-only rows (note the --eval-only after the manifest path):")
    print("  cd /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2")
    print("  sbatch --array=0-14 --gpus=A100-SXM4-80GB:1 slurm/run_gpu_array.sbatch \\")
    print(f"    {ROOT}/outputs/manifests/mar_ne_evalonly_manifest.csv --eval-only")


if __name__ == "__main__":
    main()
