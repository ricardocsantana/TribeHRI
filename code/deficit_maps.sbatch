#!/bin/bash
# Rebuild the vertexwise accuracy deficit maps, then the Yeo-17 network contrasts that read
# them. code/deficit_maps.py had no submitter and was being run by hand; it reads ~30 GB of
# vertex_maps.npz, so it belongs on a compute node.
#
# Why this is being re-run (2026-09-16): every map in outputs/deficit_maps/ was Sep 9
# 14:09-14:58 while all six of its input arms are Sep 10 or later.
#   - ne_condition is genuinely stale: it reads ne_loro_r2r, retrained 09-14 with
#     sub-46_run-01 excluded. That is a real change to the data, not a re-score.
#   - human_deficit / robot_deficit / interaction read the four Marseille paired arms, which
#     were rewritten by the 09-10 2 Hz speaker-state re-score. Those maps are taken from
#     `corr__all`, and the re-score's all-timepoint drift was verified 0.0, so they should
#     come back numerically identical. If they do not, something other than the re-score
#     changed and the diff is the finding -- check before accepting the new file.
#
# yeo_contrasts.py is chained here rather than submitted separately because it reads these
# maps and nothing else; running it against half-written maps is the failure this avoids.
#   sbatch code/deficit_maps.sbatch
#SBATCH --job-name=deficit_maps
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:${PYTHONPATH:-}

# Keep the previous maps so the Marseille no-change expectation can actually be tested.
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p "outputs/deficit_maps/prev_${STAMP}"
for f in condition_diagonal effect_interaction effect_test effect_training \
         human_deficit interaction ne_condition robot_deficit; do
  [[ -f "outputs/deficit_maps/${f}.npz" ]] && cp -p "outputs/deficit_maps/${f}.npz" "outputs/deficit_maps/prev_${STAMP}/"
done
echo "previous maps kept in outputs/deficit_maps/prev_${STAMP}"

python -u code/deficit_maps.py

echo "=== drift against the kept copies ==="
python -u - "outputs/deficit_maps/prev_${STAMP}" <<'PY'
import numpy as np, sys
from pathlib import Path
prev = Path(sys.argv[1]); cur = prev.parent
for p in sorted(prev.glob("*.npz")):
    a, b = np.load(p, allow_pickle=True), np.load(cur / p.name, allow_pickle=True)
    keys = sorted(set(a.files) & set(b.files))
    worst, where = 0.0, ""
    for k in keys:
        x, y = a[k], b[k]
        if x.shape != y.shape:
            print(f"{p.name:<26} {k}: shape changed {x.shape} -> {y.shape}")
            continue
        if not np.issubdtype(x.dtype, np.number) or x.dtype == bool:
            # bool masks and subject-id strings: compare for equality, not magnitude.
            # An earlier version routed these through the numeric branch's dtype test and
            # printed "shape/dtype changed" for every one of them -- they had not changed.
            if not np.array_equal(x, y):
                print(f"{p.name:<26} {k}: CHANGED ({int(np.sum(x != y))} of {x.size} entries)")
            continue
        d = np.nanmax(np.abs(x.astype(float) - y.astype(float))) if x.size else 0.0
        if d > worst:
            worst, where = d, k
    print(f"{p.name:<26} max|delta| = {worst:.3e}  ({where})")
PY

# yeo_contrasts.py takes the map names positionally (`maps`, nargs="+"); calling it bare
# exits 2 and, with `set -e`, fails the whole job after deficit_maps.py has already done its
# work. yeo_contrasts.sbatch passes them through $EXTRA_ARGS for the same reason.
#
# ne_condition is deliberately NOT in this list. NeuroEngage's conditions were run on
# disjoint cohorts, so deficit_maps.py writes it as a two-sample Welch map with keys
# {mean_h2h, mean_r2r, tested, significant} and no `per_subject`. yeo_contrasts.py's
# network_test reads `per_subject` unconditionally and dies with a bare KeyError on it,
# after silently completing every map listed before it. A network-level NE condition
# control needs a two-sample test that does not exist in yeo_contrasts.py yet.
python -u code/yeo_contrasts.py \
  human_deficit robot_deficit interaction \
  effect_training effect_test effect_interaction condition_diagonal
echo "=== done ==="
