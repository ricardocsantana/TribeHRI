#!/bin/bash
# The twelve cells of the LOSO big table: three pooled training sets x four test columns.
#
#   row 1  Marseille pooled       mar_pooled_b2h          (LOSO, both MAR conditions)
#   row 2  NeuroEngage pooled     ne_pooled_b2h           (LOSO, both NE conditions)
#   row 3  both corpora pooled    mar_ne_loso             (LOSO, all four groups)
#
# Every cell is read through the trained GENERIC readout row (subject_head: average), because
# under LOSO the tested subject's own row never receives gradient. Every column is scored on
# the eval dataset that already defines it -- marseille_pooled_b2h/b2r and
# neuroengage_pooled_b2h/b2r -- so the three rows share their held-out runs fold-for-fold and
# every row-to-row comparison is within-column. Accuracy LEVELS still must not be compared
# across columns: the cross-corpus diagnosis shows Marseille's columns carry a block-onset floor
# worth 61-67% of a LOSO cell that NeuroEngage's do not.
#
# Ten rows here; the two diagonal cells of row 1 (mar_pooled_b2h/b2r_avgsubj) are already
# current and are not resubmitted.
#
#   bash code/submit_loso_bigtable.sh --dry-run
#   bash code/submit_loso_bigtable.sh [--dependency afterok:JOBID[:JOBID]]
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/loso_bigtable_manifest.csv

WANT="mar_ne_loso_mar_hh mar_ne_loso_mar_hr mar_ne_loso_ne_hh mar_ne_loso_ne_hr \
mar_pooled_loso_ne_hh mar_pooled_loso_ne_hr ne_pooled_loso_mar_hh ne_pooled_loso_mar_hr \
ne_pooled_b2h_avgsubj ne_pooled_b2r_avgsubj"

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family transfer --output "$MANIFEST"
python "$ROOT/code/_stamp_config.py" "$MANIFEST" "$CONFIG"

ARRAY=$(python - "$MANIFEST" "$CONFIG" "$WANT" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
assert all(r.get("config") == sys.argv[2] for r in rows), "config column missing or wrong"
want = set(sys.argv[3].split())
idx = [i for i, r in enumerate(rows) if r["name"] in want]
found = {rows[i]["name"] for i in idx}
missing = want - found
assert not missing, f"not in the transfer config: {sorted(missing)}"
assert len(idx) == 5 * len(want), f"expected {5*len(want)} rows, got {len(idx)}"
# Every cell must be read through the trained generic row, or it is not comparable to the
# others -- a LOSO cell scored through the held-out subject's untrained row is 5-19% low.
for r in (rows[i] for i in idx):
    assert r.get("subject_head") == "average", f"{r['name']}: subject_head={r.get('subject_head')!r}"
ranges, start, prev = [], idx[0], idx[0]
for i in idx[1:]:
    if i != prev + 1:
        ranges.append((start, prev)); start = i
    prev = i
ranges.append((start, prev))
sys.stderr.write(f"  {len(idx)} rows across {len(found)} cells\n")
print(",".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges))
PY
)
echo "Array spec: ${ARRAY}"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

DEP=()
[[ "${1:-}" == "--dependency" ]] && DEP=(--dependency="$2")

# Eval-only, but the 71-row mar_ne_loso predictor still needs the fat card to load.
sbatch "${DEP[@]}" --array="${ARRAY}%5" --gpus=A100-SXM4-80GB:1 \
       --job-name=loso-bigtable slurm/run_gpu_array.sbatch "$MANIFEST"
