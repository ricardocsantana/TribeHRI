#!/bin/bash
# The two controls the E2 ablation needs before it can be read.
#
#   ctrl_*        the four untransformed arms retrained TODAY. The pstatic arms are otherwise
#                 being compared against numbers trained weeks ago, so part of the 1-3% they
#                 move is run-to-run variance. Without this the 1.71 -> 1.31 interaction drop
#                 cannot be attributed to the ablation at all.
#
#   frozeneval_*  the untransformed CHECKPOINTS scored on frozen inputs, via --eval-only
#                 against symlinks in outputs/tribe_finetune/frozeneval_*/fold-*/best.ckpt.
#                 This is the apples-to-apples comparison with Shapley, which is likewise an
#                 inference-time switch-off of a model trained WITH the channel.
#
#                 It exists to resolve a 16x discrepancy: Shapley puts the three partner
#                 channels at ~0.08 of accuracy, and retraining without them cost 0.005. A
#                 constant input cannot feed a correlation over time, so both cannot describe
#                 the same model. If this drops ~0.08 the gap is the refitted model
#                 compensating through the untouched own-voice channel and the block-onset
#                 clock. If it drops 0.005 too, Shapley is overstating those channels and that
#                 is a bigger problem than the hypothesis.
#
#   bash code/submit_e2_controls.sh --dry-run
#   bash code/submit_e2_controls.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/e2_controls_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_finetune --output "$MANIFEST"
python - "$MANIFEST" "$CONFIG" <<'PY'
import csv, sys
path, config = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path)))
fields = list(rows[0].keys()) + ([] if "config" in rows[0] else ["config"])
for r in rows:
    r["config"] = config
with open(path, "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=fields); w.writeheader(); w.writerows(rows)
print(f"  stamped config column on {len(rows)} rows")
PY

read -r CTRL FROZEN < <(python - "$MANIFEST" "$ROOT" <<'PY'
import csv, os, sys
rows = list(csv.DictReader(open(sys.argv[1])))
out = []
for tag in ("ctrl_", "frozeneval_"):
    idx = [i for i, r in enumerate(rows) if r["run_name"].startswith(tag)]
    assert len(idx) == 20, f"{tag}: expected 20 rows, got {len(idx)}"
    assert idx == list(range(idx[0], idx[-1] + 1)), f"{tag} rows not contiguous"
    out.append(f"{idx[0]}-{idx[-1]}")
# --eval-only dies if the checkpoint is absent, and it would die 20 tasks deep. Check first.
missing = []
for r in rows:
    if r["run_name"].startswith("frozeneval_"):
        p = os.path.join(sys.argv[2], "outputs", "tribe_finetune",
                         r["run_name"], f"fold-{r['fold']}", "best.ckpt")
        if not os.path.exists(p):
            missing.append(p)
assert not missing, f"{len(missing)} frozeneval checkpoints missing, e.g. {missing[0]}"
sys.stderr.write("  all 20 frozeneval checkpoints resolve\n")
print(" ".join(out))
PY
)
echo "  ctrl rows       ${CTRL}   (train)"
echo "  frozeneval rows ${FROZEN}   (--eval-only)"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

sbatch --array="${CTRL}%4" --job-name=e2-ctrl slurm/run_gpu_array.sbatch "$MANIFEST"
# --eval-only is forwarded to run_manifest_row.py for every task in this array, which is why
# the range is restricted to the frozeneval block alone.
sbatch --array="${FROZEN}%4" --job-name=e2-frozen slurm/run_gpu_array.sbatch "$MANIFEST" --eval-only
