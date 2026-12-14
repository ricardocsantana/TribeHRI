#!/bin/bash
# tab:netscale seeds: 8 (group, seed) chains train -> {Shapley, transfer rerun} -> delete, 3 lanes
# (peak ~3 x 25 GB checkpoints; quota at 261G of hard 375G). Manifests: code/build_seeds_shapley.py.
set -euo pipefail
P=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr
T=$P/TribeHRI; M=$T/outputs/manifests; FT=$T/outputs/tribe_finetune
L=$T/code/run_gpu_array_arrhenius.sbatch; DEL=$T/code/arr_delete_ckpts.sbatch
cd $P/dialog2brain/tribev2
lane() {
  local prev="" d
  for u in "$@"; do
    g=${u%%:*}; s=${u##*:}
    run=$(/usr/bin/python3 -c 'import csv,sys; r=next(csv.DictReader(open(sys.argv[1]))); print(r["output_dir"].rstrip("/")+"/"+r["run_name"])' $M/arr_s${g}_${s}_train.csv)
    [[ "$run" == "$FT/"*"_s$s" ]] || { echo "bad run dir $run"; exit 1; }
    d=(); [[ -n "$prev" ]] && d=(--dependency=afterany:$prev)
    t=$(sbatch --parsable -J tri_n${g}t$s "${d[@]}" --array=0-4 $L $M/arr_s${g}_${s}_train.csv)
    h=$(sbatch --parsable -J tri_n${g}h$s --dependency=afterok:$t --array=0-9 $L $M/arr_s${g}_${s}_shapley.csv)
    x=$(sbatch --parsable -J tri_n${g}x$s --dependency=afterok:$t --array=0-9 $L $M/arr_s${g}_${s}_rerun.csv)
    prev=$(sbatch --parsable -J tri_n${g}d$s --dependency=afterok:$h:$x $DEL $run)
    echo "group $g seed $s: train $t shapley $h rerun $x delete $prev ($run)"
  done
}
lane 1:34 2:36 1:37
lane 2:34 1:36 2:37
lane 1:35 2:35
