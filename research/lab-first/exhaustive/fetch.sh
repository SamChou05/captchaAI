#!/usr/bin/env bash
# Run in a new scratch directory alongside the archived scripts and scores.
set -euo pipefail

rev=6c4d09ba60a6d5041cde68a739d7526f91a02e37
source_url=https://codeload.github.com/JonathanKlees/Uncertainty-aware-Object-Detection
curl -fsSL --retry 2 "$source_url/tar.gz/$rev" -o authors.tar.gz
mkdir -p study
tar -xzf authors.tar.gz -C study --strip-components=1 "Uncertainty-aware-Object-Detection-$rev/our_datasets/unbiased_samples"
mirror=https://huggingface.co/datasets/merve/coco/resolve/9e50abcdc1361852f34841af4939cbcd2d37c92f
curl -fsSL --retry 2 "$mirror/annotations/instances_val2017.json" -o orig-instances.json
rem=https://huggingface.co/datasets/kdexd/coco-rem/resolve/87e991af381412ae4b6fff5f017172d9fd206813
curl -fsSL --retry 2 "$rem/instances_valrem.json.zip" -o rem.zip
unzip -op rem.zip instances_valrem.json > instances_valrem.json
