#!/bin/bash
# Arrhenius launcher for TribeHRI CPU analyses (the brainai env is aarch64, so it runs on a GH200 node).
#   cd $T && sbatch code/run_analysis_arrhenius.sbatch code/SCRIPT.py [args...]
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH -J tri_cpu
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x-%j.out
set -eo pipefail
cd /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/code:${PYTHONPATH:-}
export MPLBACKEND=Agg OMP_NUM_THREADS=16
/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python -u "$@"
