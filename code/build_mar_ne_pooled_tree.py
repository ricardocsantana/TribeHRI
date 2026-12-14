#!/usr/bin/env python
"""Build the combined Marseille+NeuroEngage union tree for Grid 2's MAR+NE pooled row.

Both corpora already have clean per-modality trees with identical layouts
(audio, audio_operator, audio_participant, brain, speaker_state, text_without_tags,
video), so this is a pure symlink tree -- no re-extraction, nothing copied.

WHY THE RENAME. Subject ids collide: Marseille uses sub-01..25 and NeuroEngage-HH uses
sub-01..33, overlapping on 20 ids. tribe_finetune builds its subject index from
`sorted({run.key.subject})` and linear_ridge/_parse_key recovers the subject by splitting
a run id on its first "_", so a naive union would silently merge a Marseille participant
and a NeuroEngage participant into ONE readout row -- two different brains sharing one
personalised projection. Every subject is therefore prefixed by corpus:

    marseille_paired/sub-01/brain/sub-01_run-01_conv-01_brain.parquet
      -> mar_ne_pooled/mar-sub-01/brain/mar-sub-01_run-01_conv-01_brain.parquet
    neuroengage_pooled/sub-02/brain/sub-02_run-01_brain.parquet
      -> mar_ne_pooled/ne-sub-02/brain/ne-sub-02_run-01_brain.parquet

`data.feature_path` composes `root/<subject>/<folder>/<run_id>_<suffix>.parquet`, so
renaming the subject directory and the filename stem in lockstep is all that is needed;
no loader change, and "mar-sub-01".split("_")[0] still recovers the subject.

Symlinks point at the RESOLVED target (the sources are themselves symlink trees), so this
tree does not break if an intermediate tree is rearranged.

TIMESCALE CAVEAT, deliberately carried rather than fixed: Marseille runs are 60 TRs and
NeuroEngage runs are 600. With window_trs=100 a Marseille run pads to a single window
while an NE run yields 6, so the pooled arm sees ~592 Marseille windows against ~810 NE
windows -- close in window count despite the 4.4:1 run-count imbalance. Worth stating in
any writeup of the MAR+NE row; it is not something the union tree can or should correct.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

CLEAN = Path("/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/datasets_clean")
SOURCES = {"mar": CLEAN / "marseille_paired", "ne": CLEAN / "neuroengage_pooled"}
TARGET = CLEAN / "mar_ne_pooled"


def build(dry_run: bool) -> None:
    made = skipped = 0
    per_corpus: dict[str, dict[str, int]] = {}
    for prefix, source in SOURCES.items():
        subjects = sorted(p for p in source.iterdir() if p.is_dir() and p.name.startswith("sub-"))
        runs: set[str] = set()
        for subject_dir in subjects:
            new_subject = f"{prefix}-{subject_dir.name}"
            for modality_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                out_dir = TARGET / new_subject / modality_dir.name
                if not dry_run:
                    out_dir.mkdir(parents=True, exist_ok=True)
                for path in sorted(modality_dir.glob("*.parquet")):
                    if not path.name.startswith(subject_dir.name + "_"):
                        raise ValueError(f"Unexpected filename, subject prefix missing: {path}")
                    new_name = f"{prefix}-{path.name}"
                    link = out_dir / new_name
                    if modality_dir.name == "brain":
                        runs.add(new_name[: -len("_brain.parquet")])
                    if dry_run:
                        made += 1
                        continue
                    target = Path(os.path.realpath(path))
                    if link.is_symlink() or link.exists():
                        if link.is_symlink() and Path(os.path.realpath(link)) == target:
                            skipped += 1
                            continue
                        link.unlink()
                    link.symlink_to(target)
                    made += 1
        per_corpus[prefix] = {"subjects": len(subjects), "runs": len(runs)}

    verb = "would create" if dry_run else "created"
    for prefix, counts in per_corpus.items():
        print(f"{prefix:4s} subjects={counts['subjects']:3d} runs={counts['runs']:4d}")
    print(f"{verb} {made} symlinks, {skipped} already correct -> {TARGET}")

    if not dry_run:
        # Every brain file must have a matching file in every other modality directory,
        # or load_runs will fail mid-array with a FileNotFoundError instead of here.
        missing = []
        for subject_dir in sorted(p for p in TARGET.iterdir() if p.is_dir()):
            modalities = sorted(p.name for p in subject_dir.iterdir() if p.is_dir())
            brains = sorted(p.name[: -len("_brain.parquet")] for p in (subject_dir / "brain").glob("*.parquet"))
            for modality in modalities:
                if modality == "brain":
                    continue
                for run_id in brains:
                    if not (subject_dir / modality / f"{run_id}_{modality}.parquet").exists():
                        missing.append(f"{subject_dir.name}/{modality}/{run_id}")
        if missing:
            raise SystemExit(f"INCOMPLETE: {len(missing)} missing modality files, e.g. {missing[:5]}")
        print("coverage check OK: every run has every modality")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    build(parser.parse_args().dry_run)
