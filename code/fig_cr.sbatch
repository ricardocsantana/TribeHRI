#!/bin/bash
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 01:00:00
#SBATCH -J tri_fig
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x_%j.out
# Camera-ready: seed-mean table for Fig 2b / tab:transfer, then paper_stats and paper_figures on it.
set -uo pipefail
T=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
cd $T
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:$T/code:${PYTHONPATH:-}
export MPLBACKEND=Agg OMP_NUM_THREADS=16 PAPER_STATS_SKIP_MISSING=1
PY=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python
step() { echo; echo "######## $*"; "$@" && echo "######## OK: $1 $2" || echo "######## FAILED: $*"; }
for s in 34 35 36 37; do
  [[ -f outputs/tables/arr_trs${s}_subject_means.csv ]] || step $PY -u -m dialog2brain.aggregate --config configs/tribehri.yaml --input-dir $T/outputs/transfer_seeds/s$s --output-dir $T/outputs/tables --prefix arr_trs$s
done
step $PY -u code/seed_tables.py
ln -sfn arr_trseed_subject_means.csv outputs/tables/transfer2_subject_means.csv
step $PY -u code/paper_stats.py
step $PY -u code/paper_figures.py
echo "######## DONE"
