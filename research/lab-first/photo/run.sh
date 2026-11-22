#!/bin/bash
# Run from a scratch copy with the three original zip archives.
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_bin=${PPSD_PYTHON:-python3}
image_bin=${IMAGE_PYTHON:-$python_bin}
mkdir -p cache/frames cache/vision results
case "${1:-all}" in
  inputs)
    "$image_bin" describe.py
    clang -O2 -fobjc-arc -framework Foundation -framework Vision vision.m -o cache/vision_tool
    cache/vision_tool cache/frames.txt cache/vision
    "$image_bin" prepare.py
    "$python_bin" mapping.py
    "$python_bin" bootstrap.py
    ;;
  main)
    "$python_bin" marginal.py
    "$python_bin" episodes.py
    "$python_bin" summarize.py
    "$python_bin" robust.py
    "$python_bin" aggregate.py
    "$python_bin" early.py
    ;;
  panels)
    "$python_bin" panel.py
    "$python_bin" panel_oracle.py
    "$python_bin" gate.py
    ;;
  preflut)
    "$python_bin" preflut_run.py
    "$python_bin" pref_summary.py
    "$python_bin" preflut_run.py --chronological
    "$python_bin" pref_summary.py --chronological
    ;;
  all)
    for mode in inputs main panels preflut; do bash run.sh "$mode"; done
    ;;
  *) exit 2 ;;
esac
