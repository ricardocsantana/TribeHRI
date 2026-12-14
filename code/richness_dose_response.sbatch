#!/bin/bash
# Per-participant richness gap against per-participant Shapley gap and transfer cost
# Reads outputs/separability/runs.csv, outputs/deficit_maps/*.npz and
# outputs/tables/s2_subject_means.csv only -- nothing retrained, no GPU.
#
#   sbatch code/richness_dose_response.sbatch
#SBATCH --job-name=dose_response
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -u code/richness_dose_response.py ${EXTRA_ARGS:-}
