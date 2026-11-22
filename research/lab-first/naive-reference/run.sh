#!/usr/bin/env bash
# Execute from a working copy of the archive. Downloads are cached by checksum.
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for stage in fetch source tan features; do python3 "$stage.py"; done
python3 outside.py extract
python3 four.py extract
mkdir -p results
python3 four_board.py score
for stage in evaluate direct stronger outside four foils summary verify; do python3 "$stage.py"; done
