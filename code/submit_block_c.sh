#!/bin/bash
# Block c on Arrhenius (Table 2): five pooled source models, two lanes in parallel, each group
#   train -> transfer evals -> Shapley -> delete checkpoints. Peak ~2 x 25 GB. Manifests: code/build_block_c.py.
set -euo pipefail
P=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr
T=$P/TribeHRI; M=$T/outputs/manifests
L=$T/code/run_gpu_array_arrhenius.sbatch; DEL=$T/code/arr_delete_ckpts.sbatch
n() { echo $(( $(wc -l < "$1") - 2 )); }
rundir() { /usr/bin/python3 -c 'import csv,sys; r=next(csv.DictReader(open(sys.argv[1]))); print(r["output_dir"].rstrip("/")+"/"+r["run_name"])' "$1"; }
cd $P/dialog2brain/tribev2
lane() {
  local prev="" d
  for g in "$@"; do
    tr=$M/arr_c${g}_train.csv; run=$(rundir $tr)
    d=(); [[ -n "$prev" ]] && d=(--dependency=afterany:$prev)
    t=$(sbatch --parsable -J tri_c${g}t "${d[@]}" --array=0-$(n $tr) $L $tr)
    x=$(sbatch --parsable -J tri_c${g}x --dependency=afterok:$t --array=0-$(n $M/arr_c${g}_transfer.csv) $L $M/arr_c${g}_transfer.csv)
    s=$(sbatch --parsable -J tri_c${g}s --dependency=afterok:$x --array=0-$(n $M/arr_c${g}_shapley.csv)%10 $L $M/arr_c${g}_shapley.csv)
    prev=$(sbatch --parsable -J tri_c${g}d --dependency=afterok:$s $DEL $run)
    echo "group $g ($run): train $t transfer $x shapley $s delete $prev"
  done
}
lane 5 2
lane 1 3 4
