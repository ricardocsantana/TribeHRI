#!/bin/bash
# Resubmit the E0c rows that did not finish.
#
# The first pass lost the POOLED arms to CUDA OOM -- `ne_loro_b2*` (45 subjects) and
# `mar_ne_pooled_*` / `mar_ne_balanced_*` (70). Those carry a per-subject readout, so memory
# scales with the cohort, and the single-condition arms all passed. The failure was
# fragmentation as much as size: 31.0 GiB allocated on a 39.5 GiB card with 7.8 GiB reserved
# but unallocated, which `expandable_segments` reclaims without needing a fatter GPU.
#
# Rows are found by STALE OR MISSING OUTPUT, not by parsing sacct. "Missing" alone is not
# enough and the first version of this script was wrong because of it: every affected arm ran
# weeks ago, so its output directory still holds a perfectly good metrics.csv from BEFORE the
# split changed, and a presence check reports the whole set as done.
#
# Two tests, either of which marks a row stale:
#   1. metrics.csv older than the split file it was supposedly trained on (mtime)
#   2. run_summary.json's per-fold run counts disagree with the current split's
# The second survives a file being touched or copied; the first catches a run that crashed
# before writing a summary. This makes the script re-runnable -- run it again afterwards and
# it queues whatever is still stale, or nothing.
#
#   bash code/submit_e0c_retry.sh --dry-run
#   bash code/submit_e0c_retry.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
MANIFEST=$ROOT/outputs/manifests/e0c_retrain_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "$TRIBEV2"

# Deliberately NOT rebuilt. The array already in flight indexes this exact file, and the
# tribe_finetune manifest gained 40 rows today (the E2 controls), so regenerating it would
# renumber everything underneath a running job.
[[ -f "$MANIFEST" ]] || { echo "ERROR: $MANIFEST missing -- rebuild via code/submit_e0c_retrain.sh" >&2; exit 1; }

ARRAY=$(python - "$MANIFEST" "$ROOT" <<'PY'
import csv, os, sys

AFFECTED = {
    "neuroengage_robot", "neuroengage_loro_b2h", "neuroengage_loro_b2r", "neuroengage_loro_r2r",
    "neuroengage_pooled_b2h", "neuroengage_pooled_b2r",
    "mar_ne_pooled_b2marhh", "mar_ne_pooled_b2marhr", "mar_ne_pooled_b2nehh", "mar_ne_pooled_b2nehr",
    "mar_ne_balanced_b2marhh", "mar_ne_balanced_b2marhr", "mar_ne_balanced_b2nehh",
    "mar_ne_balanced_b2nehr",
}
import json

rows = list(csv.DictReader(open(sys.argv[1])))
root = sys.argv[2]
splits_dir = os.path.join(root, "splits")


def split_path(dataset):
    p = os.path.join(splits_dir, f"{dataset}_5fold.json")
    return p if os.path.exists(p) else None


def fold_counts(dataset, fold):
    p = split_path(dataset)
    if not p:
        return None
    manifest = json.load(open(p))
    for f in manifest["folds"]:
        if int(f["fold"]) == int(fold):
            return {k: len(f.get(k, [])) for k in ("train", "validation", "test")}
    return None


missing = []
for i, r in enumerate(rows):
    if r["train_dataset"] not in AFFECTED and r["eval_dataset"] not in AFFECTED:
        continue
    out = r.get("output_dir") or os.path.join(root, "outputs", "tribe_finetune")
    if not os.path.isabs(out):
        out = os.path.join(root, out)
    fold_dir = os.path.join(out, r["run_name"], f"fold-{r['fold']}")
    metrics = os.path.join(fold_dir, "metrics.csv")
    if not os.path.exists(metrics):
        missing.append(i)
        continue
    # (1) produced before the split it claims to be trained on?
    sp = split_path(r["train_dataset"])
    if sp and os.path.getmtime(metrics) < os.path.getmtime(sp):
        missing.append(i)
        continue
    # (2) run counts disagree with the current split?
    summary = os.path.join(fold_dir, "run_summary.json")
    want = fold_counts(r["train_dataset"], r["fold"])
    if want and os.path.exists(summary):
        got = (json.load(open(summary)) or {}).get("runs") or {}
        if any(int(got.get(k, -1)) != v for k, v in want.items()):
            missing.append(i)

if not missing:
    sys.stderr.write("  nothing stale -- every affected row matches the current splits\n")
    print("")
    raise SystemExit(0)

from collections import Counter
for name, n in sorted(Counter(rows[i]["run_name"] for i in missing).items()):
    sys.stderr.write(f"    {name:<26} {n} folds\n")
sys.stderr.write(f"  {len(missing)} rows to resubmit\n")

ranges, start, prev = [], missing[0], missing[0]
for i in missing[1:]:
    if i != prev + 1:
        ranges.append((start, prev)); start = i
    prev = i
ranges.append((start, prev))
print(",".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges))
PY
)
[[ -z "$ARRAY" ]] && exit 0
echo "Array spec: ${ARRAY}"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

if squeue -u "$USER" --name=e0c-retrain --noheader 2>/dev/null | grep -q .; then
  echo "ERROR: the first e0c-retrain array is still in flight. Wait for it, or its tasks and" >&2
  echo "       these will contend for the same GPUs and OOM each other." >&2
  exit 1
fi

# Berzelius has BOTH 40GB and 80GB A100 nodes (node[001-060] vs node[061-093]) and
# run_gpu_array.sbatch asks for a bare `--gpus=1`, so which one you get is luck. Every task
# that OOMed in the first pass drew a 40GB card; these same arms trained fine in September
# because they happened to draw 80GB ones. The work did not change -- the allocation did.
#
# So request the memory explicitly rather than retrying into the same lottery. The pooled
# arms carry a per-subject readout over 45-70 subjects, which is what does not fit.
# expandable_segments is kept as well: 7.8 of the 39.5 GiB was lost to allocator
# fragmentation, so it buys headroom even on the larger card.
# Default is any GPU plus expandable_segments, because the arithmetic says that is enough:
# 31.0 GiB was actually allocated against a 39.5 GiB card, and the overflow came from the
# 7.8 GiB the allocator was holding reserved-but-unused. Reclaim that and it fits with room.
#
# `--fat` escalates to an 80GB node instead. Verified schedulable (`sbatch --test-only` placed
# it on node081), but those 33 nodes are far more contended than the 60 40GB ones, so pinning
# to them can mean a long queue wait for a job that would have run anywhere. Use it only if a
# retry OOMs again.
#
# `--gpus=<type>:<count>` replaces the script's bare `--gpus=1` cleanly; a separate --gres
# alongside it risks being read as a second, additional GPU request.
GPU_ARG=()
[[ "${1:-}" == "--fat" ]] && GPU_ARG=(--gpus=A100-SXM4-80GB:1) && echo "  requesting an 80GB node"

sbatch --array="${ARRAY}%3" --job-name=e0c-retry \
  "${GPU_ARG[@]}" \
  --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  slurm/run_gpu_array.sbatch "$MANIFEST"
