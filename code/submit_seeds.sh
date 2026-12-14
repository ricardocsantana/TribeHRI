#!/bin/bash
# Fig 2b seed check: 8 (group, seed) chains train -> transfer -> delete, 4 lanes of 2 in sequence
# (peak ~4 x 25 GB checkpoints; project quota soft 250G / hard 375G). Manifests: code/build_seeds.py.
set -euo pipefail
P=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr
T=$P/TribeHRI; M=$T/outputs/manifests; FT=$T/outputs/tribe_finetune
L=$T/code/run_gpu_array_arrhenius.sbatch; DEL=$T/code/arr_delete_ckpts.sbatch
cd $P/dialog2brain/tribev2
lane() {  # lane UNIT UNIT : each "G:SEED"
  local prev="" d
  for u in "$@"; do
    g=${u%%:*}; s=${u##*:}
    run=$(/usr/bin/python3 -c 'import csv,sys; r=next(csv.DictReader(open(sys.argv[1]))); print(r["output_dir"].rstrip("/")+"/"+r["run_name"])' $M/arr_s${g}_${s}_train.csv)
    [[ "$run" == "$FT/"*"_s$s" ]] || { echo "bad run dir $run"; exit 1; }
    d=(); [[ -n "$prev" ]] && d=(--dependency=afterany:$prev)
    t=$(sbatch --parsable -J tri_s${g}t$s "${d[@]}" --array=0-4 $L $M/arr_s${g}_${s}_train.csv)
    x=$(sbatch --parsable -J tri_s${g}x$s --dependency=afterok:$t --array=0-9 $L $M/arr_s${g}_${s}_transfer.csv)
    prev=$(sbatch --parsable -J tri_s${g}d$s --dependency=afterok:$x $DEL $run)
    echo "group $g seed $s: train $t transfer $x delete $prev ($run)"
  done
}
lane 1:34 2:36
lane 2:34 1:36
lane 1:35 2:37
lane 2:35 1:37
