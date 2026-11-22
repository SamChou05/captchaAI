#!/bin/bash
# Numerical replay using the archived visual features, marks and decisions.
set -eo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
py="${PYTHON:-python3}"
run(){
  report="$1"
  shift
  "$py" "$@" | cmp - "$report"
}
run times.json times.py
run results.json evaluate.py
run student.json student.py
run offer.json offer.py
run compact.json compact.py
run objects.json objects.py
cd confirm
export PYTHONPATH=..
run results.json run.py 1000
cd ../unselected
run results.json run_audit.py 1000 raw
run mixed.json run_audit.py 1000 mixed
