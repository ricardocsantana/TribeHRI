#!/bin/bash
# Main-text figures + per-network appendix tables for tribehri_2027. CPU only, offline;
# reads finished artifacts under outputs/ and writes into tribehri_2027/{figures,generated}.
#   sbatch code/static_vector_distance.sbatch
#SBATCH --job-name=static_vector_distance
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

python -u code/static_vector_distance.py
