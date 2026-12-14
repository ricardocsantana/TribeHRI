#!/bin/bash
# Re-aggregate transfer + tribe_finetune after the LOSO big-table run (2026-09-15) and the
# ne_pooled_b2h/b2r retrain that went with it.
#
# New prefixes rather than an overwrite: the historical tables stay reproducible, and the
# ne_pooled rows in them are the pre-sub-46 values the artifact carries with a dagger.
#   sbatch code/aggregate_bigtable.sbatch
#SBATCH --job-name=aggregate_bigtable
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:${PYTHONPATH:-}

python -u -m dialog2brain.aggregate --config configs/tribehri.yaml \
  --input-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/transfer \
  --output-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/tables \
  --prefix bigtable
python -u -m dialog2brain.aggregate --config configs/tribehri.yaml \
  --input-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/tribe_finetune \
  --output-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/tables \
  --prefix bigtable_ft

python -u code/loso_bigtable.py --prefix bigtable
