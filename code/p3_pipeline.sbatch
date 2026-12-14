#!/bin/bash
# P3 on Arrhenius: re-aggregate tables from the Arrhenius reruns, then every CPU stats step that
# feeds the paper. Berzelius versions of the outputs are in outputs/reference_berzelius/.
# Raw-video measures (optical flow, face landmarks) are NOT recomputed (no Marseille video here).
#   cd $T && sbatch code/p3_pipeline.sbatch
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 03:00:00
#SBATCH -J tri_p3
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x-%j.out
set -uo pipefail
T=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
cd $T
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:$T/code:${PYTHONPATH:-}
export MPLBACKEND=Agg OMP_NUM_THREADS=16 PAPER_STATS_SKIP_MISSING=1
PY=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python
step() { echo; echo "######## $*"; "$@" && echo "######## OK: $1 $2" || echo "######## FAILED: $*"; }
mkdir -p outputs/tables
step $PY -u -m dialog2brain.aggregate --config configs/tribehri.yaml --input-dir $T/outputs/tribe_finetune --output-dir $T/outputs/tables --prefix arr_ft
step $PY -u -m dialog2brain.aggregate --config configs/tribehri.yaml --input-dir $T/outputs/transfer --output-dir $T/outputs/tables --prefix arr_tr
cd outputs/tables
for suf in all_metrics fold_means summary subject_means subject_summary; do
  for p in s2 loro balcheck state2hz_ft bigtable_ft; do ln -sfn arr_ft_$suf.csv ${p}_$suf.csv; done
  for p in transfer2 state2hz_tr bigtable; do ln -sfn arr_tr_$suf.csv ${p}_$suf.csv; done
done
cd $T
step $PY -u code/paper_stats.py
step $PY -u code/loso_bigtable.py --prefix bigtable
step $PY -u code/modality_separability.py
step $PY -u code/richness_dose_response.py
step $PY -u code/ne_dose_response.py
step $PY -u code/net_contrasts.py
step $PY -u code/inputs_summary.py
echo "######## DONE"
