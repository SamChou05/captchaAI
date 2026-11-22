#!/bin/bash
# Run from an empty scratch directory. Argument is the upstream data/raw_data directory.
set -eu
script_dir="$(cd "$(dirname "$0")" && pwd)"
export RUSH_DATA="$(cd "$1" && pwd)"
export PYTHONPATH="$script_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${PYTHON:-python3}"
"$PYTHON" "$script_dir/load.py"
"$PYTHON" "$script_dir/packet.py"
cp "$script_dir/packet/answers.csv" packet/
"$PYTHON" "$script_dir/graph.py"
"$PYTHON" "$script_dir/trace.py"
"$PYTHON" "$script_dir/features.py"
"$PYTHON" "$script_dir/cohort.py" > cohort.json
"$PYTHON" "$script_dir/players.py"
"$PYTHON" "$script_dir/evidence.py"
"$PYTHON" "$script_dir/analysis.py" > imitation.json
"$PYTHON" "$script_dir/difficulty.py" > difficulty.json
"$PYTHON" "$script_dir/current.py" > exploratory.json
"$PYTHON" "$script_dir/gate.py" > gate.json
