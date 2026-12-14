#!/bin/bash
# Condition separability of the model input modalities.
# Reads datasets_clean/*/sub-*/<modality>/*.parquet only -- nothing retrained, no GPU.
#
#   sbatch code/modality_separability.sbatch
#SBATCH --job-name=modality_separability
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -u code/modality_separability.py ${EXTRA_ARGS:-}
