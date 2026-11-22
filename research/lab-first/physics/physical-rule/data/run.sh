#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:..
if [[ -d inputs ]]; then
  export VIDEOPHY_CSV="$PWD/inputs" VIDEOPHY_SCORES="$PWD/inputs/scores.csv"
fi
py=${RULE_PYTHON:-python3}
"$py" select_cohort.py
(
 cd corpus
 for step in run transfer ask individual; do
   "$py" "$step.py"
 done
)
"$py" verify.py
