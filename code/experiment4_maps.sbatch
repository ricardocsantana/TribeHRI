#!/bin/bash
# Experiment 4: brain-wide view of the Experiment 3 pooled models, held-out participants.
# Reads the per-participant coalition maps the Shapley pass already wrote; no GPU, no re-fit.
#   sbatch code/experiment4_maps.sbatch
#SBATCH --job-name=experiment4_maps
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:${PYTHONPATH:-}

python -u code/experiment4_maps.py
echo "=== done ==="
