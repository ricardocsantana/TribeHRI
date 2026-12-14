#!/bin/bash
# Channel contrasts for the arms finished 2026-09-16: the LOSO 2x2 (job 17536146) and the
# Experiment 3 pooled arms (job 17536174). Neither depends on the NE LORO re-run (17537664),
# so this does not wait on it.
#
# Two families, and they answer different questions -- do not merge them:
#   loso_*   the transfer contrast: which channel carries the cost of training on the wrong
#            partner, on held-out participants. Regime-matched to outputs/paper_stats/.
#   pooled_* the Experiment 3 contrast: which channel carries the gain from adding a second
#            corpus. joint - own, within a column, so the sec:floor component cancels.
#
# All-timepoint only (--state omitted): these arms were run with eval_state "all", so no
# state-comprehension/state-production subdirectory exists for them.
#   sbatch code/shapley_contrasts_new.sbatch
#SBATCH --job-name=shapley_contrasts_new
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00

set -eo pipefail
module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate brainai
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs
export PYTHONPATH=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain/tribev2:${PYTHONPATH:-}

run () {
  echo "=== $1 vs $2 ==="
  python -u code/shapley_contrast.py --a "$1" --b "$2" || echo "FAILED: $1 vs $2"
}

# --- transfer contrast, held-out participants -------------------------------------------
# positive delta favours the matched (first-named) model
run loso_mar_h2h loso_mar_r2h      # Marseille, predicting human: matched - mismatched
run loso_mar_r2r loso_mar_h2r      # Marseille, predicting robot
run loso_ne_h2h  loso_ne_r2h       # NeuroEngage, predicting human
run loso_ne_r2r  loso_ne_h2r       # NeuroEngage, predicting robot

# --- Experiment 3: what does a second corpus add, per channel ---------------------------
# positive delta favours the JOINT model, matching the sign of the accuracy table
run pooled_mar_h_joint pooled_mar_h_own   # expected flat: +0.3%, equivalence-established
run pooled_mar_r_joint pooled_mar_r_own   # expected flat: +4.5% n.s.
run pooled_ne_h_joint  pooled_ne_h_own    # the +18.6% cell
run pooled_ne_r_joint  pooled_ne_r_own    # the +11.3% cell

echo "=== done ==="
