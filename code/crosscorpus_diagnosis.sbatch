#!/bin/bash
# Cross-corpus diagnosis: why identical embeddings predict Marseille BOLD ~2x better
# than NeuroEngage BOLD. CPU only -- reads brain parquets, held-out predictions and
# vertex/Shapley maps already on disk. Nothing retrained, no GPU.
#
#   sbatch code/crosscorpus_diagnosis.sbatch
#   SECTIONS=signal sbatch code/crosscorpus_diagnosis.sbatch
#SBATCH --job-name=crosscorpus_diag
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
python -u code/crosscorpus_diagnosis.py --sections "${SECTIONS:-all}"
