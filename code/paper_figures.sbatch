#!/bin/bash
# Main-text figures + per-network appendix tables for tribehri_2027. CPU only, offline;
# reads finished artifacts under outputs/ and writes into tribehri_2027/{figures,generated}.
#   sbatch code/paper_figures.sbatch
#SBATCH --job-name=paper_figures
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
export MPLBACKEND=Agg
python -u code/paper_figures.py
