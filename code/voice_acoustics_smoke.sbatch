#!/bin/bash
# Smoke test for code/voice_acoustics.py: 4 recordings per condition per corpus, 20
# permutations, output diverted to outputs/net_contrasts/voice_smoke/. Exercises every code
# path (both corpora, both conditions, the classifier, the ratio table, the dose-response and
# the channel check) in a couple of minutes, so a shape bug does not surface 15 minutes into
# the real run.
#   sbatch code/voice_acoustics_smoke.sbatch
#SBATCH --job-name=voice_acoustics_smoke
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -u code/voice_acoustics.py --workers 8 --limit 4 "$@"
