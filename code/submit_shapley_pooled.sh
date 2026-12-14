#!/bin/bash
# Modality Shapley on the Experiment 3 pooled arms (05_results.tex sec:pooling).
#
# Four test columns x {own-corpus pooled model, joint MAR+NE model} = 8 arms, 40 rows.
# Within a column the two rows share held-out runs fold for fold, so Shapley(joint) -
# Shapley(own) is paired within participant and differs only in the training set -- the
# channel-level version of the accuracy contrast in outputs/paper_stats/loso_bigtable.csv.
#
# These arms carry no condition contrast (every model is pooled over conditions), so they
# do NOT replace the loso_mar_*/loso_ne_* 2x2 that submit_shapley_loso.sh covers.
#
# Writes its OWN manifest rather than reusing shapley_loso_manifest.csv. That file is
# indexed by in-flight arrays (17536146, 17536170) and regenerating it under a running job
# renumbers every row underneath it -- the same trap submit_e0c_retry.sh documents.
#
# Rows are selected BY NAME, not by a hardcoded index range or count, so adding further
# explainability jobs to the config later cannot silently shift what this submits.
#
#   bash code/submit_shapley_pooled.sh --dry-run
#   bash code/submit_shapley_pooled.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/shapley_pooled_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_explainability --output "$MANIFEST"

# manifest.py never writes a `config` column and run_manifest_row.py then falls back to
# configs/paper.yaml relative to cwd, where none of the TribeHRI datasets exist. Cost a
# 20/20 failed array on 2026-09-14; stamped here for the same reason as the other submitters.
python - "$MANIFEST" "$CONFIG" <<'PY'
import csv, sys
path, config = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path)))
fields = list(rows[0].keys())
if "config" not in fields:
    fields.append("config")
for r in rows:
    r["config"] = config
with open(path, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(f"  stamped config column on {len(rows)} rows -> {config}")
PY

read -r FIRST LAST COUNT < <(python - "$MANIFEST" <<'PY'
import csv, sys

POOLED = {
    "mar_pooled_b2h_avgsubj", "mar_ne_loso_mar_hh",
    "mar_pooled_b2r_avgsubj", "mar_ne_loso_mar_hr",
    "ne_pooled_b2h_avgsubj",  "mar_ne_loso_ne_hh",
    "ne_pooled_b2r_avgsubj",  "mar_ne_loso_ne_hr",
}

rows = list(csv.DictReader(open(sys.argv[1])))
idx = [i for i, r in enumerate(rows) if r.get("transfer_condition") in POOLED]
found = {r["transfer_condition"] for r in rows if r.get("transfer_condition") in POOLED}
missing = POOLED - found
assert not missing, f"arms absent from the manifest: {sorted(missing)}"
assert len(idx) == 40, f"expected 8 arms x 5 folds = 40 rows, got {len(idx)}"
assert idx == list(range(idx[0], idx[-1] + 1)), (
    f"pooled rows are not contiguous ({idx[0]}..{idx[-1]}); an array range cannot address "
    "them -- move the pooled block back together in the explainability jobs list"
)
print(idx[0], idx[-1], len(idx))
PY
)
echo "Submitting rows ${FIRST}-${LAST} (${COUNT} jobs) from ${MANIFEST}"
python - "$MANIFEST" "$FIRST" "$LAST" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows[int(sys.argv[2]):int(sys.argv[3]) + 1]:
    if r["fold"] == "0":
        print(f"  {r['transfer_condition']:<26} eval={r['eval_dataset']:<26} -> {r['output_dir'].split('/')[-1]}")
PY

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

# run_gpu_array.sbatch must be submitted from tribev2 (it cds to SLURM_SUBMIT_DIR).
sbatch --array="${FIRST}-${LAST}%8" --job-name=shapley-pooled slurm/run_gpu_array.sbatch "$MANIFEST"
