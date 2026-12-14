#!/bin/bash
# MediaPipe detection-rate audit. Runs in an isolated venv (mediapipe 1.x + its own numpy/cv2)
# rather than `brainai`, so nothing the training pipeline depends on is touched.
#SBATCH --job-name=facemesh_shape_dose
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI}"
mkdir -p logs
export GLOG_minloglevel=2          # mediapipe is extremely chatty per inference
export MEDIAPIPE_DISABLE_GPU=1
/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/.venvs/mediapipe/bin/python -u \
  code/facemesh_shape_dose.py
