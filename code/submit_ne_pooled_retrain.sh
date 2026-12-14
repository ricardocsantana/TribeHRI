#!/bin/bash
# Retrain the NE pooled LOSO arms after the sub-46_run-01 exclusion.
#
# ne_pooled_b2h / b2r were built on 2026-09-07 from a one-off manifest and never had a
# tribe_finetune condition in configs/tribehri.yaml, so code/submit_e0c_retry.sh -- which
# derives its rows from the manifest -- could not see them. Their splits were rewritten on
# 09-14 by exclude_sub46_run01.py; nine of the ten folds disagree with the current split.
#
# These are the artifact's daggered NE LOSO pooled cells (0.0927 / 0.1030, i.e. the +21.2%
# and +1.8% "add" numbers) and row 2 of the LOSO big table.
#
#   bash code/submit_ne_pooled_retrain.sh --dry-run
#   bash code/submit_ne_pooled_retrain.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/ne_pooled_retrain_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

# Own manifest file: e0c_retrain_manifest.csv is indexed by live array 17518983.
cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_finetune --output "$MANIFEST"
python "$ROOT/code/_stamp_config.py" "$MANIFEST" "$CONFIG"

read -r FIRST LAST COUNT < <(python - "$MANIFEST" "$CONFIG" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
assert all(r.get("config") == sys.argv[2] for r in rows), "config column missing or wrong"
idx = [i for i, r in enumerate(rows) if r.get("run_name") in ("ne_pooled_b2h", "ne_pooled_b2r")]
assert idx == list(range(idx[0], idx[-1] + 1)), f"rows not contiguous: {idx}"
assert len(idx) == 10, f"expected 2 arms x 5 folds = 10 rows, got {len(idx)}"
for r in (rows[i] for i in idx):
    assert r["train_dataset"] == r["eval_dataset"], r
print(idx[0], idx[-1], len(idx))
PY
)
echo "Submitting rows ${FIRST}-${LAST} (${COUNT} jobs) from ${MANIFEST}"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

# 46-row predictor (45 NE subjects). The 09-07 pass ran these on 80 GB cards.
sbatch --array="${FIRST}-${LAST}%3" --gpus=A100-SXM4-80GB:1 \
       --job-name=ne-pooled slurm/run_gpu_array.sbatch "$MANIFEST"
