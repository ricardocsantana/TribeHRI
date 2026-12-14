#!/bin/bash
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 00:30:00
#SBATCH -J tri_neo
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x_%j.out
# Camera-ready: seed-mean table for Fig 2b / tab:transfer, then paper_stats and paper_figures on it.
set -uo pipefail
T=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
cd $T
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:$T/code:${PYTHONPATH:-}
export MPLBACKEND=Agg OMP_NUM_THREADS=16 PAPER_STATS_SKIP_MISSING=1
PY=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python
step() { echo; echo "######## $*"; "$@" && echo "######## OK: $1 $2" || echo "######## FAILED: $*"; }
# Camera-ready: NeuroEngage sensitivity paragraph (app:transfer) on the Arrhenius tables.
step $PY -u code/ne_outlier_check.py
step $PY -u code/fold0_diagnosis.py
echo "######## DONE"
