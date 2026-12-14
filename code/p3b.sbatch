#!/bin/bash
# P3b on Arrhenius: per-channel Shapley contrasts (shapley_contrast.py) for held-out runs, held-out
# participants and pooling, then the steps of p3_pipeline that need them.
#   cd $T && sbatch code/p3b.sbatch
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 03:00:00
#SBATCH -J tri_p3b
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x-%j.out
set -uo pipefail
T=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
cd $T
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:$T/code:${PYTHONPATH:-}
export MPLBACKEND=Agg OMP_NUM_THREADS=16 PAPER_STATS_SKIP_MISSING=1
PY=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python
step() { echo; echo "######## $*"; "$@" && echo "######## OK: $*" || echo "######## FAILED: $*"; }
for pair in "paired_b2h paired_b2r" "paired_h2h paired_r2h" "paired_r2r paired_h2r" "ne_b2h ne_b2r" \
            "loso_mar_h2h loso_mar_r2h" "loso_mar_r2r loso_mar_h2r" "loso_ne_h2h loso_ne_r2h" "loso_ne_r2r loso_ne_h2r" \
            "pooled_mar_h_joint pooled_mar_h_own" "pooled_mar_r_joint pooled_mar_r_own" \
            "pooled_ne_h_joint pooled_ne_h_own" "pooled_ne_r_joint pooled_ne_r_own"; do
  set -- $pair; step $PY -u code/shapley_contrast.py --a $1 --b $2
done
step $PY -u code/richness_dose_response.py
step $PY -u code/net_contrasts.py
step $PY -u code/inputs_summary.py
echo "######## DONE"
