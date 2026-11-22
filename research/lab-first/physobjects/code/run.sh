#!/bin/sh
set -eu
export PYTHONPATH="$PWD"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
model_dir=${1:?Supply the absolute path to the Qwen2.5-VL-3B-Instruct snapshot}
model_python=${MODEL_PYTHON:-python}
if [ ! -f links.json ]; then
    python public_links.py
fi
python acquire.py
python prepare.py > audit.json
python ranges.py
python measured.py
python packet.py
"$model_python" qwen.py "$model_dir"
(
    cd measured
    python ../packet.py
    "$model_python" ../qwen.py "$model_dir"
)
"$model_python" single.py "$model_dir"
python assemble.py
python evaluate.py > result.json
