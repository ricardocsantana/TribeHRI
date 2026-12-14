#!/bin/bash
# Block b on Arrhenius: seven groups, run one after another, each
#   train -> [eval-only on shared checkpoint] -> transfer evals -> Shapley -> delete checkpoints
# so only one source model's 5 checkpoints (~25 GB) exist at a time. Manifests from code/build_block_b.py.
#   bash code/submit_block_b.sh            # submit
#   bash code/submit_block_b.sh --dry-run  # print the chain only
set -euo pipefail
P=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr
T=$P/TribeHRI; M=$T/outputs/manifests; FT=$T/outputs/tribe_finetune
L=$T/code/run_gpu_array_arrhenius.sbatch; DEL=$T/code/arr_delete_ckpts.sbatch
DRY=${1:-}
n() { echo $(( $(wc -l < "$1") - 2 )); }   # last array index
rundir() { /usr/bin/python3 -c 'import csv,sys; r=next(csv.DictReader(open(sys.argv[1]))); print(r["output_dir"].rstrip("/")+"/"+r["run_name"])' "$1"; }
sub() {  # sub NAME DEP ARGS... ; prints job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  if [[ "$DRY" == "--dry-run" ]]; then echo "DRY-$name"; return; fi
  sbatch --parsable -J "$name" "${d[@]}" "$@"
}
# shared checkpoint for the NE pooled robot-test cell (train/val identical to b2h, checked 2026-12-08)
[[ "$(rundir $M/arr_b7_evalonly.csv)" == "$FT/ne_loro_b2r" ]] || { echo "unexpected b2r dir"; exit 1; }
for k in 0 1 2 3 4; do mkdir -p $FT/ne_loro_b2r/fold-$k; ln -sfn ../../ne_loro_b2h/fold-$k/best.ckpt $FT/ne_loro_b2r/fold-$k/best.ckpt; done
cd $P/dialog2brain/tribev2
prev=""
for g in 1 2 3 4 5 6 7; do
  tr=$M/arr_b${g}_train.csv
  run=$(rundir $tr)
  last=$(sub tri_b${g}t "$prev" --array=0-$(n $tr) $L $tr)
  dels=$run
  if [[ -f $M/arr_b${g}_evalonly.csv ]]; then
    last=$(sub tri_b${g}e "$last" --array=0-$(n $M/arr_b${g}_evalonly.csv) $L $M/arr_b${g}_evalonly.csv --eval-only)
    dels="$dels $(rundir $M/arr_b${g}_evalonly.csv)"
  fi
  if [[ -f $M/arr_b${g}_transfer.csv ]]; then
    last=$(sub tri_b${g}x "$last" --array=0-$(n $M/arr_b${g}_transfer.csv) $L $M/arr_b${g}_transfer.csv)
  fi
  last=$(sub tri_b${g}s "$last" --array=0-$(n $M/arr_b${g}_shapley.csv)%10 $L $M/arr_b${g}_shapley.csv)
  prev=$(sub tri_b${g}d "$last" $DEL $dels)
  echo "group $g ($run): delete job $prev [deletes: $dels]"
done
