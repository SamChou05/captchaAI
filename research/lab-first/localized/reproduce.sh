#!/bin/bash
# Full commands run from this directory. Python environments are supplied by caller.
set -euo pipefail
cd "$(dirname "$0")"
main_py="${MAIN_PY:-python3}"
vision_py="${VISION_PY:-$main_py}"
doctor_py="${DOCTOR_PY:-$vision_py}"
mkdir -p data results .work
export HF_HOME="$PWD/.work/hf"
export TMPDIR="$PWD/.work"
export XDG_CACHE_HOME="$PWD/.work/cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mode="${1:-report}"
if [[ "$mode" == report ]]; then
  "$main_py" report.py
  exit 0
fi
if [[ "$mode" == full ]]; then
  "$main_py" fetch.py all
  "$main_py" prepare.py
  "$main_py" targets.py
  "$main_py" external.py
  "$main_py" fresh.py
  for flag in '' '--sdg' '--fresh'; do
    "$vision_py" features.py .work/dino3.safetensors $flag
  done
  if [[ -z "${LLAMA_SERVER:-}" ]]; then
    tar -xf .work/llama.tar.gz -C .work
    LLAMA_SERVER="$PWD/.work/llama-b12556/llama-server"
  fi
  port="${LOCAL_PORT:-49382}"
  "$LLAMA_SERVER" --offline --host 127.0.0.1 --port "$port" --parallel 1 \
    -m .work/Qwen3.5-9B-Q4_K_M.gguf --mmproj .work/mmproj-F16.gguf \
    --ctx-size 4096 --threads 4 --gpu-layers 99 --image-min-tokens 256 --image-max-tokens 512 \
    --reasoning off --no-cache-prompt --cache-ram 0 >.work/server.log 2>&1 &
  server_pid=$!
  stop_server() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  }
  trap stop_server EXIT
  curl -fsS --retry 30 --retry-delay 1 --retry-connrefused "http://127.0.0.1:$port/health"
  kill -0 "$server_pid"
  # Running in a fresh working directory regenerates every prediction.
  "$main_py" vlm.py --port "$port"
  for folder in sdg fresh; do
    "$main_py" vlm.py --port "$port" --folder ".work/$folder" --output "data/${folder}_qwen.jsonl"
  done
  stop_server
  trap - EXIT
  for flag in '' '--sdg' '--fresh'; do
    PYTORCH_ENABLE_MPS_FALLBACK=1 "$doctor_py" doctor.py $flag
  done
elif [[ "$mode" != fit ]]; then
  echo "Usage: bash reproduce.sh [report|fit|full]" >&2
  exit 1
fi

"$main_py" verify.py
"$vision_py" train.py
"$main_py" evaluate.py
"$vision_py" adapt.py
"$main_py" report.py
