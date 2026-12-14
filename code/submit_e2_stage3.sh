#!/bin/bash
# E2 Stage 3 -- the complement of the richness ablation.
#
# The same four Marseille arms with each partner channel mean-CENTRED rather than mean-held:
# the variation the partner supplied is kept, the constant that separates a robot head from a
# human face is gone. Exactly the complement of the *_pstatic arms, and the two provably
# reconstruct the original (verified to 1.9e-06).
#
# With full and empty already known -- v(empty) = 0.128 with all four inputs zeroed -- this
# closes a 2x2 over the decomposition:
#
#                 constant   dynamics    interaction
#   full             y          y          +0.0496
#   static           y          -          +0.0444   (done)
#   residual         -          y          THIS ARM
#   empty            -          -          --
#
# It is the only cell that can say whether the two components ADD or INTERACT: the model is
# non-linear, so effect(static) + effect(residual) need not equal effect(full).
#
#   PREDICTION  if the constant carries ~80% of the asymmetry, as static implies, this arm
#               retains only ~20% -- an interaction near +0.010 against the full +0.0496.
#   FALSIFIER   it retains most of the asymmetry, which would mean either component suffices
#               on its own and the decomposition is not additive at all.
#
# Uses `residual_rescaled`, not plain `residual`: the video residual is ~30x smaller in RMS
# than anything the projector trained on, so an un-rescaled failure would be an input-scale
# artifact and its null would say nothing about richness.
#
#   bash code/submit_e2_stage3.sh --dry-run
#   bash code/submit_e2_stage3.sh
set -eo pipefail

ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
TRIBEV2=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2
CONFIG=$ROOT/configs/tribehri.yaml
MANIFEST=$ROOT/outputs/manifests/e2_stage3_manifest.csv

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai

cd "$TRIBEV2"
python -m dialog2brain.manifest --config "$CONFIG" --family tribe_finetune --output "$MANIFEST"

# Without this every row runs against tribev2's configs/paper.yaml, where none of these
# datasets exist -- see code/submit_e2_stage1.sh, which failed 20/20 tasks on exactly that.
python "$ROOT/code/_stamp_config.py" "$MANIFEST" "$CONFIG"

ARRAY=$(python "$ROOT/code/_find_block.py" "$MANIFEST" presid_ 20)
echo "  presid rows ${ARRAY}"

[[ "${1:-}" == "--dry-run" ]] && { echo "dry run -- nothing submitted"; exit 0; }

sbatch --array="${ARRAY}%4" --job-name=e2-presid slurm/run_gpu_array.sbatch "$MANIFEST"
