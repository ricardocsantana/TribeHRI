#!/bin/bash
# Modality Shapley on the LOSO 2x2, both corpora, the only regime shared by both corpora.
#
# Why this exists: the 10 Shapley arms already on disk are Marseille LORO paired arms plus
# two NE LORO diagonals, so every training contrast in network_shapley_contrasts.csv is
# Marseille-only and at a different readout regime from the accuracy grid it is meant to
# explain. These 8 arms put the channel decomposition on the same footing as
# outputs/paper_stats/ -- mar_loso_deficit_{human,robot} and ne_loso_deficit_{human,robot}.
#
# Arms are addressed by transfer_condition (all are train_dataset: none), so each is scored
# through the averaged readout row, exactly as the accuracy tables were. Addressing them by
# checkpoint_dir would score held-out subjects through an untrained row.
#
#   bash code/submit_shapley_loso.sh            # build manifest, verify, submit
#   bash code/submit_shapley_loso.sh --dry-run  # build and verify only
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/shapley_loso_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

# Rebuild the full explainability manifest. Rows 0-49 are the 10 LORO arms already on disk
# and are NOT resubmitted; the array range below is derived, not hardcoded.
#
# WARNING: this rewrites $MANIFEST even under --dry-run, and arrays submitted from this file
# index it by row number for their whole lifetime. Do not run this while a shapley array is
# in flight unless the config has only APPENDED jobs -- inserting or reordering any
# explainability job renumbers rows underneath the running array and it silently evaluates
# the wrong arms. Check `squeue -u $USER` first; to submit a new block while one is running,
# copy submit_shapley_pooled.sh, which writes its own manifest for exactly this reason.
cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_explainability --output "$MANIFEST"

# manifest.py never writes a `config` column and run_manifest_row.py then falls back to
# `configs/paper.yaml` relative to cwd -- which would run every one of these arms against
# tribev2's config, where none of the TribeHRI datasets exist. Added 2026-09-14 after the E2
# block failed 20/20 tasks on exactly this.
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

# Select BY NAME. This used to take every row carrying a transfer_condition, which was
# unambiguous while the LOSO block was the only such block. The Experiment 3 pooled arms
# (added 2026-09-16, code/submit_shapley_pooled.sh) are also transfer_condition rows, so
# that selector now spans 80 rows across two unrelated blocks and would submit both.
LOSO = {
    "mar_hh_loso_avgsubj", "s2mar_rev_zeroshot_mar_hh",
    "s2_mar_robot_avgsubj", "s1mar_zeroshot_marseille_robot",
    "ne_hh_loso_avgsubj", "s2rev_zeroshot_dialog2brain",
    "s2_ne_robot_avgsubj", "ne_hh_loso_zeroshot_ne_robot",
}

rows = list(csv.DictReader(open(sys.argv[1])))
idx = [i for i, r in enumerate(rows) if r.get("transfer_condition") in LOSO]
missing = LOSO - {r["transfer_condition"] for r in rows if r.get("transfer_condition") in LOSO}
assert not missing, f"arms absent from the manifest: {sorted(missing)}"
assert len(idx) == 40, f"expected 8 arms x 5 folds = 40 rows, got {len(idx)}"
assert idx == list(range(idx[0], idx[-1] + 1)), f"new rows are not contiguous: {idx}"
print(idx[0], idx[-1], len(idx))
PY
)
echo "Submitting rows ${FIRST}-${LAST} (${COUNT} jobs) from ${MANIFEST}"
# Bounded by LAST. This used to print from FIRST to end-of-file, which was harmless while
# the LOSO block was last in the config but listed the pooled arms as though they were
# being submitted once that block was appended (2026-09-16).
python - "$MANIFEST" "$FIRST" "$LAST" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows[int(sys.argv[2]):int(sys.argv[3]) + 1]:
    if r["fold"] == "0":
        print(f"  {r['transfer_condition']:<32} eval={r['eval_dataset']:<24} -> {r['output_dir'].split('/')[-1]}")
PY

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

# run_gpu_array.sbatch must be submitted from tribev2 (it cds to SLURM_SUBMIT_DIR).
sbatch --array="${FIRST}-${LAST}%8" --job-name=shapley-loso slurm/run_gpu_array.sbatch "$MANIFEST"
