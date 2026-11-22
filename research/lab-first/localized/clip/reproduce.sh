#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python="${MAIN_PY:-python3}"
vision="${VISION_PY:-$python}"
vlm="${VLM_PY:-$python}"
doctor="${DOCTOR_PY:-$vision}"
export PYTHONDONTWRITEBYTECODE=1
mode="${1:-report}"
if [[ "$mode" == report ]]; then
  "$python" report.py
  exit 0
fi
if [[ "$mode" != fit && "$mode" != full && "$mode" != cached ]]; then
  echo 'Usage: bash reproduce.sh [report|fit|full|cached]' >&2
  exit 1
fi
mkdir -p .work
export HF_HOME="$PWD/.work/hf"
export TMPDIR="$PWD/.work"
export XDG_CACHE_HOME="$PWD/.work/cache"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
if [[ "$mode" != cached ]]; then
  "$python" prepare.py
  if [[ "$mode" == full ]]; then
    "$python" fetch_models.py --all
    "$vlm" video_vlm.py .work/qwen
    PYTORCH_ENABLE_MPS_FALLBACK=1 "$doctor" specialist.py
  else
    "$python" fetch_models.py
  fi
  "$vision" encode.py .work/dino3.safetensors
fi
"$vision" fit.py
"$python" report.py --score
"$python" burden.py
