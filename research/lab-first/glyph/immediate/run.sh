#!/bin/bash
# Re-score the frozen evidence and both independent machine reads in a scratch copy.
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin=${REVIEW_PYTHON:-python3}
shasum -a 256 -c FROZEN.sha256
for script in run.py extensions.py sparse.py stability.py strong.py; do
  "$python_bin" "$script"
done
