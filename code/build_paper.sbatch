#!/bin/bash
# Builds BOTH tribehri_2027 PDFs in the texlive container:
#   _main.pdf      the paper
#   _appendix.pdf  the supplementary material, submitted separately
#
# They cross-reference each other through `xr`, which reads the other document's .aux, so
# neither is correct until both have been built at least twice. The loop below alternates
# them and then checks that no `??` survives in either.
#
# There is no pdflatex on Berzelius, only the apptainer image at .texbuild/texlive.sif, and
# the build must not run on the login node. Bind /proj so the container sees both the image
# and the sources -- and keep the sources under /proj, since /tmp is node-local and a build
# staged there is invisible here.
#   sbatch code/build_paper.sbatch
#SBATCH --job-name=build_paper
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err
#SBATCH --account=Berzelius-2026-153
#SBATCH --partition=berzelius-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -eo pipefail
USER_ROOT=/nobackup/proj/disk/naiss2025-22-767/personal/caldasr
PAPER="$USER_ROOT/tribehri_2027"
SIF="$USER_ROOT/.texbuild/texlive.sif"
cd "${SLURM_SUBMIT_DIR:-$USER_ROOT/TribeHRI}"
mkdir -p logs
cd "$PAPER"

run() { apptainer exec -B /proj "$SIF" "$@"; }

# Pass 1 gives each document an .aux for the other to read; passes 2-3 let the xr references,
# the bibliography and the float placement all settle.
for doc in _main _appendix; do
  run pdflatex -interaction=nonstopmode "$doc.tex" >/dev/null || true
  run bibtex "$doc" >/dev/null || true
done
for pass in 2 3; do
  for doc in _main _appendix; do
    run pdflatex -interaction=nonstopmode "$doc.tex" >/dev/null || true
  done
done

status=0
for doc in _main _appendix; do
  echo "=== $doc ==="
  errors=$(grep -ac '^!' "$doc.log" || true)
  refs=$(grep -ac 'Warning: Reference' "$doc.log" || true)
  cites=$(grep -ac 'Citation.*undefined' "$doc.log" || true)
  boxes=$(grep -ac 'Overfull \\hbox' "$doc.log" || true)
  echo "errors $errors | undefined refs $refs | undefined cites $cites | overfull hboxes $boxes"
  grep -a 'Output written' "$doc.log" || true
  grep -a '^!' -A3 "$doc.log" | head -20 || true
  grep -a 'Warning: Reference\|Citation.*undefined' "$doc.log" | head -10 || true
  [ "$errors" -eq 0 ] && [ "$refs" -eq 0 ] && [ "$cites" -eq 0 ] || status=1
done
exit "$status"
