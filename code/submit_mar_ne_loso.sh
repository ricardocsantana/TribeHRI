#!/bin/bash
# Row 3 of the LOSO big table: pooled MAR+NE training under leave-one-SUBJECT-out.
#
# Grid 2's existing MAR+NE row (mar_ne_b2*) is LORO -- train+validation span all 70 subjects,
# so every tested person is scored through their own trained readout row. The per-corpus
# pooled rows the table compares it against (mar_pooled_b2*, ne_pooled_b2*) are LOSO. This
# arm is the missing third row in that regime: fold i's held-out subjects are excluded from
# all four corpus x condition groups at once.
#
# Split: code/build_mar_ne_loso_splits.py -> splits/mar_ne_loso_5fold.json
# 70 subjects -> 71-row predictor, ~11.6 GB per checkpoint. 80 GB card required.
#
# The four reported cells are NOT this arm's own test scores -- under LOSO a tested subject's
# readout row never receives gradient. They come from the mar_ne_loso_{mar,ne}_{hh,hr}
# transfer rows (subject_head: average), submitted afterwards by code/submit_loso_bigtable.sh.
#
#   bash code/submit_mar_ne_loso.sh --dry-run
#   bash code/submit_mar_ne_loso.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/mar_ne_loso_train_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

# Written to its own file: e0c_retrain_manifest.csv is indexed by a live array (17518983) and
# regenerating it would renumber rows underneath a running job.
cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_finetune --output "$MANIFEST"
python "$ROOT/code/_stamp_config.py" "$MANIFEST" "$CONFIG"

read -r FIRST LAST COUNT < <(python - "$MANIFEST" "$CONFIG" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
assert all(r.get("config") == sys.argv[2] for r in rows), "config column missing or wrong"
idx = [i for i, r in enumerate(rows) if r.get("run_name") == "mar_ne_loso"]
assert idx, "no mar_ne_loso rows -- is the arm in tribe.manifest_conditions?"
assert idx == list(range(idx[0], idx[-1] + 1)), f"rows not contiguous: {idx}"
assert len(idx) == 5, f"expected 5 folds, got {len(idx)}"
for r in (rows[i] for i in idx):
    assert r["train_dataset"] == r["eval_dataset"] == "mar_ne_loso", r
print(idx[0], idx[-1], len(idx))
PY
)
echo "Submitting rows ${FIRST}-${LAST} (${COUNT} folds) from ${MANIFEST}"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

# 71-row predictor: ~48 GB with Adam states. Will not fit a 40 GB card.
sbatch --array="${FIRST}-${LAST}%2" --gpus=A100-SXM4-80GB:1 \
       --job-name=marne-loso slurm/run_gpu_array.sbatch "$MANIFEST"
