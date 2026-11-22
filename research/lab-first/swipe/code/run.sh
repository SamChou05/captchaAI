#!/bin/sh
set -eu
# Run in a clean temporary directory containing the scripts and manifest.
export PYTHONPATH=.
export OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python acquire.py
swipe_lib=swipe-library-e8ade0e03bc18e9609e1f56afbd4394049185a99
unzip -oq libpin.zip
c++ -shared -fPIC -std=c++17 -O3 -I "$swipe_lib/include" bridge.cpp "$swipe_lib/src/beam_search.cpp" "$swipe_lib/src/trie.cpp" "$swipe_lib/src/unicode_case.cpp" -o bridge.so
python prepare.py > audit.json
python synth.py
python encode.py
python calibrate.py
python russian.py
python adapt.py german azerty spanish russian
python gate.py
python pack.py
python summarize.py > summary.json
python time_study.py
python timing_first.py
python time_check.py
python time_summary.py --pack > time_summary.json
