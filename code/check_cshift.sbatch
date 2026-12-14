#!/bin/bash
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -J tri_cshift_chk
#SBATCH -o /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI/logs/%x-%j.out
set -eo pipefail
cd /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/TribeHRI
/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python -u code/check_cshift.py
