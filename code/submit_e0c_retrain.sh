#!/bin/bash
# E0c -- retrain every arm whose split changed when sub-46_run-01 was removed.
#
# `code/exclude_sub46_run01.py` rewrote 14 split files, so every arm that trains or evaluates on
# one of them now has results on disk that no longer match the splits beside them. That is a
# worse state than the defect was: the numbers look fine and quietly describe a training set
# that no longer exists. This resubmits them.
#
# Rows are DERIVED from the affected dataset names, not hardcoded, because they are not
# contiguous -- two randinit/S2 arms sit at 25-34 and the pooled ones at 105-159, and a
# hardcoded range would either miss arms or retrain finished Marseille ones.
#
# Marseille-only arms are untouched by the split change and are deliberately NOT included:
# the -18% result, the whole paired 2x2 and the E2 ablation all stand.
#
# Transfer-family rows (the NE LOSO cells) are NOT submitted here. They preload these
# checkpoints, so they have to run after this finishes, not beside it.
#
#   bash code/submit_e0c_retrain.sh --dry-run
#   bash code/submit_e0c_retrain.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/e0c_retrain_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_finetune --output "$MANIFEST"

# Without this every row runs against tribev2's configs/paper.yaml -- see
# code/submit_e2_stage1.sh, which failed 20/20 tasks on exactly that.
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
import csv, sys
# Exactly the 14 split files rewritten by exclude_sub46_run01.py, as dataset names.
AFFECTED = {
    "neuroengage_robot", "neuroengage_loro_b2h", "neuroengage_loro_b2r", "neuroengage_loro_r2r",
    "neuroengage_pooled_b2h", "neuroengage_pooled_b2r",
    "mar_ne_pooled_b2marhh", "mar_ne_pooled_b2marhr", "mar_ne_pooled_b2nehh", "mar_ne_pooled_b2nehr",
    "mar_ne_balanced_b2marhh", "mar_ne_balanced_b2marhr", "mar_ne_balanced_b2nehh",
    "mar_ne_balanced_b2nehr",
}
rows = list(csv.DictReader(open(sys.argv[1])))
assert all(r.get("config") == sys.argv[2] for r in rows), "config column missing or wrong"
idx = [i for i, r in enumerate(rows)
       if r["train_dataset"] in AFFECTED or r["eval_dataset"] in AFFECTED]
assert idx, "no affected rows -- did the dataset names change?"
# No Marseille-only arm may sneak in: its split did not change and retraining it would
# silently replace a finished result with a differently-seeded one.
for i in idx:
    r = rows[i]
    assert r["train_dataset"] in AFFECTED or r["eval_dataset"] in AFFECTED, r["run_name"]
# Collapse to sbatch's comma-separated range syntax.
ranges, start, prev = [], idx[0], idx[0]
for i in idx[1:]:
    if i != prev + 1:
        ranges.append((start, prev)); start = i
    prev = i
ranges.append((start, prev))
sys.stderr.write(f"  {len(idx)} rows across {len({rows[i]['run_name'] for i in idx})} arms\n")
for a, b in ranges:
    sys.stderr.write(f"    rows {a}-{b}\n")
print(",".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges))
PY
)
echo "Array spec: ${ARRAY}"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

sbatch --array="${ARRAY}%5" --job-name=e0c-retrain slurm/run_gpu_array.sbatch "$MANIFEST"
