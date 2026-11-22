# Reproduce the two offline probes

Copy this folder into a temporary working directory and run commands there. The score alone needs NumPy, the authors’ timing CSV and the archived predictions. Full reproduction additionally needs OpenCV, PyMuPDF, the public inputs and local model runtime. The runs used Python 3.12.16, NumPy 2.5.4 and OpenCV 5.0.0 on Apple silicon with the Metal backend. Commands use Bash.

```bash
curl -fL https://raw.githubusercontent.com/S2-group/JSS-2022-web-performance-rep-pkg/6cb96b7dc72a8791d83379c0dc3ef86f4fcbf7a6/userstudy-tools/results.csv -o results.csv
python -E -B score.py
shasum -a 256 -c outputs.sha256
```

## Download from the authors

```bash
data=https://raw.githubusercontent.com/S2-group/JSS-2022-web-performance-rep-pkg/6cb96b7dc72a8791d83379c0dc3ef86f4fcbf7a6
curl -fL "$data/userstudy-tools/results.csv" -o results.csv
for i in {1..6}; do
    curl -fL "$data/userstudy/app/src/assets/video$i.mp4" -o "video$i.mp4"
done
curl -fL https://arxiv.org/pdf/2610.32482v1 -o wait.pdf
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b12556/llama-b12556-bin-macos-arm64.tar.gz -o llama.tar.gz
shasum -a 256 -c inputs.sha256
tar -xf llama.tar.gz
python -E -B industrial.py extract
python -E -B pixels.py
```

## Local models

Both checkpoints use Q4_K_M language weights. The 2B model comes from the original authors. The 9B uses Unsloth's quantization of the Qwen checkpoint. The models have Apache 2.0 licenses. Training overlap with these published dashboards is unknown. The original analysis used the 2B files from an existing local cache. [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF), [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [9B quantization](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF), [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12556)

```bash
q2=https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503
q9=https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5
small=Qwen3VL-2B-Instruct-Q4_K_M.gguf
proj=mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf
large=Qwen3.5-9B-Q4_K_M.gguf
for f in "$small" "$proj"; do curl -fL "$q2/$f" -o "$f"; done
for f in "$large" mmproj-F16.gguf; do curl -fL "$q9/$f" -o "$f"; done
shasum -a 256 -c weights.sha256
```

Start one server command at a time in the shell holding these variables. Run its Python commands in a second terminal after the server reports ready, then stop that server with Ctrl+C. Sampling is greedy with grammar-constrained replies. All image and text inputs are specified in `observe.py` and `industrial.py`. Network access during inference is limited to loopback.

```bash
server=llama-b12556/llama-server
flags=(--offline --host 127.0.0.1 --parallel 1 --gpu-layers 99 --cache-ram 0)
dashboard=(--ctx-size 2048 --image-min-tokens 256 --image-max-tokens 384)
industry=(--ctx-size 4608 --image-min-tokens 1024 --image-max-tokens 1024)

"$server" "${flags[@]}" "${dashboard[@]}" -m "$small" --mmproj "$proj" --port 23562
# Second terminal
python -E -B observe.py q2 23562

"$server" "${flags[@]}" "${dashboard[@]}" -m "$large" --mmproj mmproj-F16.gguf --reasoning off --port 23563
# Second terminal
python -E -B observe.py q9 23563
python -E -B observe.py q9_revised 23563
python -E -B score.py

"$server" "${flags[@]}" "${industry[@]}" -m "$large" --mmproj mmproj-F16.gguf --reasoning off --port 23564
# Second terminal
python -E -B industrial.py 23564
python -E -B industrial.py compare 23564
shasum -a 256 -c outputs.sha256
```

Floating-point values, decoding and model answers may vary across platforms. The original recordings, figures and weights are governed by their respective authors' terms.
