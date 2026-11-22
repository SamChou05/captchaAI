#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export JOYSTICK_CACHE="${JOYSTICK_CACHE:-/private/tmp/joystick}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here:$here/../flow:$here/../ranking${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mkdir -p "$JOYSTICK_CACHE/switch"
for script in measure reversals rank_events dense control external_check; do
    python3 "$here/$script.py"
done
