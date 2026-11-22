#!/bin/sh
# Run from the scratch folder produced by fetch.py.
set -eu
base=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$base${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 "$base/prepare.py"
python3 "$base/select_tracks.py" 2
python3 "$base/select_tracks.py" 10
python3 "$base/summarize.py" >results.json
python3 "$base/pooled.py" >pooled.json
python3 "$base/phase.py" >phase.json
python3 "$base/expert.py" >expert.json
python3 "$base/transfer.py" >transfer.json
