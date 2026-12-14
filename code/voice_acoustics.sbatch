#!/bin/bash
# Raw-waveform acoustics of the partner's voice, both corpora, operator track only.
# CPU only, offline; reads WAVs plus finished tables under outputs/ and writes into
# outputs/net_contrasts/. Nothing is retrained and no embedding is touched.
#   sbatch code/voice_acoustics.sbatch
#SBATCH --job-name=voice_acoustics
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs

# Keep BLAS single-threaded: the parallelism is the process pool, and 16 workers each
# spawning 16 BLAS threads oversubscribes the node badly.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Extra arguments are passed straight through, so the degradation arms are
#   sbatch code/voice_acoustics.sbatch --target-snr 12
# and the undegraded arm is
#   sbatch code/voice_acoustics.sbatch --check-channels
python -u code/voice_acoustics.py --workers 16 "$@"
