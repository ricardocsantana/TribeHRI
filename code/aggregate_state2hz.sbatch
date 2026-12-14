#!/bin/bash
# Re-aggregate tribe_finetune + transfer after the 2 Hz speaker-state re-score.
# Writes NEW prefixes (state2hz_ft / state2hz_tr) rather than overwriting the historical
# tables: their all-timepoint rows are still exactly valid (verified drift 0.0), only the
# state-resolved rows changed, so the old tables stay reproducible.
#   sbatch code/aggregate_state2hz.sbatch
#SBATCH --job-name=aggregate_state2hz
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
  --input-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/tribe_finetune \
  --output-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/tables \
  --prefix state2hz_ft
python -u -m dialog2brain.aggregate --config configs/tribehri.yaml \
  --input-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/transfer \
  --output-dir /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/tables \
  --prefix state2hz_tr
