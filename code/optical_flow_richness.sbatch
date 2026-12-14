#!/bin/bash
# Main-text figures + per-network appendix tables for tribehri_2027. CPU only, offline;
# reads finished artifacts under outputs/ and writes into tribehri_2027/{figures,generated}.
#   sbatch code/optical_flow_richness.sbatch
#SBATCH --job-name=optical_flow_richness
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

python -u code/optical_flow_richness.py
