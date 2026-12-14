#!/bin/bash
# P3c: dose-response and the Section 5.2 summaries, after fixing richness_dose_response's map filename.
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 01:00:00
#SBATCH -J tri_p3c
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x-%j.out
set -uo pipefail
T=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
cd $T
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:$T/code:${PYTHONPATH:-}
export MPLBACKEND=Agg OMP_NUM_THREADS=16
PY=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python
step() { echo; echo "######## $*"; "$@" && echo "######## OK: $*" || echo "######## FAILED: $*"; }
step $PY -u code/richness_dose_response.py
step $PY -u code/net_contrasts.py
step $PY -u code/inputs_summary.py
echo "######## DONE"
