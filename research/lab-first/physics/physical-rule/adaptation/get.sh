#!/usr/bin/env bash
set -eu
origin=https://huggingface.co/datasets/videophysics
curl -fsSL --retry 3 "$origin/videophy2_train/resolve/5c2a69593b39d28a77ef2b9dbf7acbd2b9f38f6c/videophy2_training.csv" -o train.data
curl -fsSL --retry 3 "$origin/videophy2_test/resolve/90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b/videophy2_test.csv" -o test.data
curl -fsSL --retry 3 "$origin/videophy2_autoeval_scores/resolve/5d6fd05cd3d8f0a86a1da828bb44df6f42cf699c/videophy2_autoeval_scores.csv" -o scores.csv
