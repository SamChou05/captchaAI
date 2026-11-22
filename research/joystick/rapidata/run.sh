#!/usr/bin/env bash
# The supplied work directory holds the source videos and all derived data.
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
work="${1:?Specify the external working directory}"
mkdir -p "$work"
cd "$work"
export PYTHONPATH="$scripts${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 LOKY_MAX_CPU_COUNT=1
for script in prepare flow prior panel route baseline summarize; do
  python3 "$scripts/$script.py"
done
