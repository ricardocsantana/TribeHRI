#!/bin/bash
# Sweep every input run in both corpora for export defects.
# Reads datasets_clean/* only -- nothing retrained, no GPU.
#
#   sbatch code/input_padding_audit.sbatch
#   EXTRA_ARGS=--fast sbatch code/input_padding_audit.sbatch
#SBATCH --job-name=input_audit
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -u code/input_padding_audit.py ${EXTRA_ARGS:-}
