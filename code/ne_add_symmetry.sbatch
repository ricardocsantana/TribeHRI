#!/bin/bash
# Analyses for the three research questions (RQ2 symmetry, RQ3 features-attribution and proxy tests).
# Reads outputs/tables/*_subject_means.csv only -- nothing retrained, no GPU.
#
#   sbatch code/ne_add_symmetry.sbatch
#SBATCH --job-name=ne_add_symmetry
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -u code/ne_add_symmetry.py ${EXTRA_ARGS:-}
