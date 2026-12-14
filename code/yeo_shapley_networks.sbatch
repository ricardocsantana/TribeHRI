#!/bin/bash
# Surface renders for the Yeo-contrast artifact figures. CPU only, offline
# (fsaverage5 ships inside nilearn; nothing is downloaded).
#   sbatch code/yeo_shapley_surfaces.sbatch
#SBATCH --job-name=yeo_shapley
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs
export MPLBACKEND=Agg
python -u code/yeo_shapley_networks.py
