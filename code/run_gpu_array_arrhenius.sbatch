#!/bin/bash
# Arrhenius launcher for TribeHRI manifests: one array task per manifest row.
# Submit FROM dialog2brain/tribev2 (run_manifest_row.py lives there):
#   cd $P/dialog2brain/tribev2 && sbatch --array=0-N%K $P/TribeHRI/code/run_gpu_array_arrhenius.sbatch MANIFEST.csv [--eval-only]
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 06:00:00
#SBATCH -J tribehri
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x-%A_%a.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python run_manifest_row.py "$@" --row "${SLURM_ARRAY_TASK_ID}"
