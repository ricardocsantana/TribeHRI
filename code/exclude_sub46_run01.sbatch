#!/bin/bash
# Remove sub-46_run-01 from the splits and the clean trees.
# Pure filesystem + JSON; no GPU. Pass EXTRA_ARGS=--dry-run to preview.
#
#   EXTRA_ARGS=--dry-run sbatch code/exclude_sub46_run01.sbatch
#   sbatch code/exclude_sub46_run01.sbatch
#SBATCH --job-name=excl_sub46
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs
python -u code/exclude_sub46_run01.py ${EXTRA_ARGS:-}
