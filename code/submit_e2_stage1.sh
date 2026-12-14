#!/bin/bash
# E2 Stage 1 -- the richness ablation on Marseille's paired 2x2.
#
# Four arms, identical to marseille_paired_{h2h,h2r,r2h,r2r} in every respect -- same runs,
# same split files, same fold assignment, same condition -- except that all three PARTNER
# channels are replaced by their own per-run temporal mean. The partner's identity survives
# exactly; everything they did moment to moment is gone. audio_participant is untouched: the
# participant's own speech is the negative control and has to stay intact.
#
# This is the only test in the project where richness is removed and nothing else is. The two
# corpora differ in richness but also in language, scanner, cohort and protocol; the
# per-participant dose-response (r = +0.46) is observational. Here it
# is a manipulation.
#
#   PREDICTION  the transfer asymmetry collapses (interaction d_z = 1.71 on the untransformed
#               arms; h2h 0.2590 / h2r 0.2017 / r2h 0.1834 / r2r 0.2211)
#   FALSIFIER   it survives, meaning the model was riding on partner identity all along
#
# Marseille-only, so sub-46 does not touch it and it is independent of the NeuroEngage
# retraining tail.
#
#   bash code/submit_e2_stage1.sh            # build manifest, verify, submit
#   bash code/submit_e2_stage1.sh --dry-run  # build and verify only
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/e2_stage1_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

# Rebuild the whole tribe_finetune manifest. Rows before the pstatic block are arms already on
# disk and are NOT resubmitted; the array range is derived from the manifest, not hardcoded,
# so inserting a row above them cannot silently retrain something finished.
cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_finetune --output "$MANIFEST"

# manifest.py never writes a `config` column, and run_manifest_row.py falls back to
# `configs/paper.yaml` RELATIVE TO CWD when it is absent -- so without this every row runs
# against tribev2's own config, where none of the TribeHRI datasets exist. Doing it in the
# script is what stops it recurring. The
# first submission of this block failed exactly here, 20/20 tasks, KeyError on the dataset name.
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

read -r FIRST LAST COUNT < <(python - "$MANIFEST" "$CONFIG" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
assert all(r.get("config") == sys.argv[2] for r in rows), "config column missing or wrong"
idx = [i for i, r in enumerate(rows) if "pstatic" in r.get("run_name", "")]
assert idx, "no pstatic rows -- is the E2 block still in tribe.manifest_conditions?"
assert idx == list(range(idx[0], idx[-1] + 1)), f"rows are not contiguous: {idx}"
assert len(idx) == 20, f"expected 4 arms x 5 folds = 20 rows, got {len(idx)}"
# Each cell's cross lives in its split file, so train and eval must name the SAME dataset --
# naming two would apply the human/robot cross twice and train the wrong model.
for r in (rows[i] for i in idx):
    assert r["train_dataset"] == r["eval_dataset"], \
        f"{r['run_name']}: train {r['train_dataset']} != eval {r['eval_dataset']}"
print(idx[0], idx[-1], len(idx))
PY
)
echo "Submitting rows ${FIRST}-${LAST} (${COUNT} jobs) from ${MANIFEST}"
python - "$MANIFEST" "$FIRST" "$LAST" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows[int(sys.argv[2]):int(sys.argv[3]) + 1]:
    if r["fold"] == "0":
        print(f"  {r['run_name']:<34} dataset={r['train_dataset']}")
PY

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

# run_gpu_array.sbatch must be submitted from tribev2 (it cds to SLURM_SUBMIT_DIR).
sbatch --array="${FIRST}-${LAST}%5" --job-name=e2-pstatic slurm/run_gpu_array.sbatch "$MANIFEST"
