#!/bin/bash
# E0c, second stage -- re-run every TRANSFER arm invalidated by removing sub-46_run-01.
#
# Run this only after the finetune stage (code/submit_e0c_retrain.sh) has finished: every arm
# here preloads a checkpoint that stage rebuilds, so running them beside it scores the old
# weights.
#
# WHY THIS IS DERIVED AND NOT A LIST. A transfer arm can be invalidated two ways, and the
# second is invisible if you only look at dataset names:
#
#   1. its eval or train split changed          -- 10 arms
#   2. its SOURCE CHECKPOINT was retrained      -- 3 more, and they are the easy ones to miss
#
# The three found only by (2) are `nepooled_zeroshot_mar_hh`, `nepooled_zeroshot_mar_hr` --
# which evaluate on MARSEILLE and so look untouched -- and `s2rev_zeroshot_dialog2brain`,
# which evaluates on the NE human cohort that contains no sub-46 data at all. That last one is
# the NE LOSO robot->human cell, i.e. one half of the "robot-trained loses nothing"
# equivalence result: sub-46 contributes no runs to it, but the model scoring it is trained on
# NE robot runs, so the cell moves anyway.
#
# Source resolution follows the pipeline's own convention: source_weights `foo` resolves
# through `paths.foo_checkpoint_dir`, and the basename of that directory is the finetune arm
# that produced it.
#
#   bash code/submit_e0c_transfer.sh --dry-run
#   bash code/submit_e0c_transfer.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/e0c_transfer_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family transfer --output "$MANIFEST"

# Without this every row runs against tribev2's configs/paper.yaml -- the E2 block failed
# 20/20 tasks on exactly that. See code/submit_e2_stage1.sh.
python - "$MANIFEST" "$CONFIG" <<'PY'
import csv, sys
path, config = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path)))
fields = list(rows[0].keys()) + ([] if "config" in rows[0] else ["config"])
for r in rows:
    r["config"] = config
with open(path, "w", newline="") as handle:
    w = csv.DictWriter(handle, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"  stamped config column on {len(rows)} rows")
PY

ARRAY=$(python - "$MANIFEST" "$CONFIG" <<'PY'
import csv, os, re, sys

CONFIG = sys.argv[2]
text = open(CONFIG).read()
# source_weights `foo` -> paths.foo_checkpoint_dir -> the finetune arm that wrote it.
CKPT = {m.group(1): os.path.basename(m.group(2))
        for m in re.finditer(r"^\s{2}(\w+)_checkpoint_dir:\s*(\S+)", text, re.M)}

# The finetune arms code/submit_e0c_retrain.sh rebuilds.
RETRAINED = {
    "mar_ne_b2marhh", "mar_ne_b2marhr", "mar_ne_b2nehh", "mar_ne_b2nehr",
    "mar_ne_bal_b2marhh", "mar_ne_bal_b2marhr", "mar_ne_bal_b2nehh", "mar_ne_bal_b2nehr",
    "ne_loro_b2h", "ne_loro_b2r", "ne_loro_r2r",
    "randinit_neuroengage_loro_r2r", "s2_hronly_neuroengage_robot",
}
# The 14 split files exclude_sub46_run01.py rewrote, as dataset names.
AFFECTED_DS = {
    "neuroengage_robot", "neuroengage_loro_b2h", "neuroengage_loro_b2r", "neuroengage_loro_r2r",
    "neuroengage_pooled_b2h", "neuroengage_pooled_b2r",
    "mar_ne_pooled_b2marhh", "mar_ne_pooled_b2marhr", "mar_ne_pooled_b2nehh", "mar_ne_pooled_b2nehr",
    "mar_ne_balanced_b2marhh", "mar_ne_balanced_b2marhr", "mar_ne_balanced_b2nehh",
    "mar_ne_balanced_b2nehr",
}

rows = list(csv.DictReader(open(sys.argv[1])))
assert all(r.get("config") == CONFIG for r in rows), "config column missing or wrong"

idx = []
for i, r in enumerate(rows):
    why = []
    if CKPT.get(r["source_weights"], "") in RETRAINED:
        why.append(f"source {CKPT[r['source_weights']]}")
    if r["eval_dataset"] in AFFECTED_DS:
        why.append("eval split")
    if r["train_dataset"] in AFFECTED_DS:
        why.append("train split")
    if why:
        idx.append(i)
        if r["fold"] == "0":
            sys.stderr.write(f"    {r['name']:<34} {'; '.join(why)}\n")
assert idx, "no affected rows -- has the retrained-arm list drifted?"

ranges, start, prev = [], idx[0], idx[0]
for i in idx[1:]:
    if i != prev + 1:
        ranges.append((start, prev)); start = i
    prev = i
ranges.append((start, prev))
sys.stderr.write(f"  {len(idx)} rows across {len({rows[i]['name'] for i in idx})} arms\n")
print(",".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges))
PY
)
echo "Array spec: ${ARRAY}"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

# Refuse to run while the finetune stage is still in flight -- these arms would load the
# checkpoints it is midway through replacing.
if squeue -u "$USER" --name=e0c-retrain --noheader 2>/dev/null | grep -q .; then
  echo "ERROR: e0c-retrain is still queued or running. Wait for it -- these arms preload its checkpoints." >&2
  exit 1
fi

# DEP lets this chain behind another array. The LOSO big-table array (17526359) scores four of
# the same rows -- mar_ne_loso_ne_{hh,hr} and mar_pooled_loso_ne_{hh,hr} -- and two arrays writing
# the same outputs/transfer/<name>/fold-N directory is a race, not a duplicate.
#   bash code/submit_e0c_transfer.sh --dependency afterany:17526359
DEP=()
[[ "${1:-}" == "--dependency" ]] && DEP=(--dependency="$2")

sbatch "${DEP[@]}" --array="${ARRAY}%5" --gpus=A100-SXM4-80GB:1 \
       --job-name=e0c-transfer slurm/run_gpu_array.sbatch "$MANIFEST"
