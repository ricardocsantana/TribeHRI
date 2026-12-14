#!/bin/bash
# Consolidates the Section 5.2 evidence -- encoder inputs, optical flow, face landmarks, raw
# voice acoustics, and the dose-response for all of them -- into two tidy CSVs for the figure.
# Reads finished artifacts only; nothing is recomputed from audio or video.
#   sbatch code/inputs_summary.sbatch
#SBATCH --job-name=inputs_summary
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

python -u code/inputs_summary.py
