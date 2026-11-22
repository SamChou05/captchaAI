#!/bin/bash
# Run in a scratch copy or in the archived study folder.
set -eo pipefail
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
py="${PYTHON:-python3}"
run(){
  report="$1"
  shift
  "$py" "$@" | cmp - "$report"
}
run trained.json study.py all.npz
run reviews.json review.py all.npz
run policies.json policy.py all.npz
run gpt_trained.json study.py gpt.npz
run gpt_review.json review.py gpt.npz
run gpt_policy.json policy.py gpt.npz
run gpt_sensitivity.json sensitivity.py gpt.npz
run forecast.json forecast.py gpt.npz
run intensity/results.json intensity_eval.py intensity/intensity.npz
run intensity/policy.json intensity_policy.py intensity/intensity.npz
cd emonet
export PYTHONPATH=.:..
run results.json evaluate.py
run bounds.json bounds.py
run residual.json residual.py
