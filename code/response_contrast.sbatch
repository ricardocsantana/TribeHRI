#!/bin/bash
# Does the MEASURED response differ between a human and a synthetic partner?
# Reads outputs/tables/*_subject_means.csv only -- nothing retrained, no GPU.
#
#   sbatch code/response_contrast.sbatch
#SBATCH --job-name=response_contrast
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -u code/response_contrast.py ${EXTRA_ARGS:-}
