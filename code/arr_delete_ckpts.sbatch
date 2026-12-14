#!/bin/bash
# Delete a trained arm's checkpoints once every fold has its metrics.csv (block-b lifecycle).
#   sbatch --dependency=afterok:<last job of the group> code/arr_delete_ckpts.sbatch RUN_DIR [RUN_DIR ...]   (full path: output_dir/run_name)
# Only reached when the whole group succeeded (afterok). Refuses any arm with a missing fold.
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 1
#SBATCH -t 00:10:00
#SBATCH -J tri_del
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x-%j.out
set -euo pipefail
for run in "$@"; do
  for k in 0 1 2 3 4; do
    [[ "$run" == /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/outputs/* ]] || { echo "REFUSE: $run outside TribeHRI/outputs"; exit 1; }
    [[ -f "$run/fold-$k/metrics.csv" ]] || { echo "REFUSE: $run fold-$k has no metrics.csv"; exit 1; }
  done
done
for run in "$@"; do
  for k in 0 1 2 3 4; do
    f="$run/fold-$k/best.ckpt"
    if [[ -L "$f" ]]; then rm "$f"; echo "unlinked $f"
    elif [[ -f "$f" ]]; then rm "$f"; echo "deleted  $f"; fi
  done
done
df -h /nobackup/proj/disk | tail -1
