# Reproduce the audiovisual timing study

Run in Bash from this folder. The CPU path downloads the original rating tables and uses the archived local model scores. Sources retain the media, individual ballots and model checkpoints. The scores contain newly computed numbers and IDs. The inference path uses two separate PyTorch environments on Apple silicon. The original run used Python 3.12.16.

## Recompute the results from saved model responses

```bash
set -eu
archive="$PWD"
work=$(mktemp -d)
cp ./*.py input.sha256 "$work/"
cd "$work"
for file in "$archive"/scores/*.jsonl.gz; do
  name=$(basename "$file" .gz)
  gzip -dc "$file" > "$name"
done
python3.12 -m venv stats-env
stats-env/bin/pip install numpy==2.5.4 pandas==3.1.1 scipy==1.18.1 scikit-learn==1.9.1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
stats-env/bin/python fetch.py 0
for script in votes analyze selection known; do stats-env/bin/python "$script.py"; done
shasum -a 256 -c input.sha256
for file in "$archive"/results/*.json; do cmp "$file" "${file##*/}"; done
```

`fetch.py 0` retrieves the 1,000 benchmark targets and 80,001 original ratings from the pinned SyncReward data. `known.py` retrieves the two Amazon cleaned rating tables through `known_data.py`. The comparison scripts write `voting.json`, `matched.json`, `selection.json` and `known.json`. Some machines can differ in floating-point precision. [SyncReward data](https://huggingface.co/datasets/Guan123/SyncReward-Data/tree/a7904b6d5901563ce4aad55d5daad4e601c58630) · [Amazon judgments](https://github.com/amazon-science/avgen-eval-toolkit/tree/9cf014ba2c02551f4494cae685607ca3b5328f43/Human_Annotations)

## Download only the selected clips

```bash
stats-env/bin/python fetch.py 20
stats-env/bin/python fetch.py -1
stats-env/bin/python known_data.py
```

`fetch.py` reads the end of each needed ZIP to obtain member offsets, then retrieves the requested MP4s by HTTP byte range. It checks their uncompressed length and CRC32 against the published ZIP directory. The first command selects the 20 lowest SHA-256 video paths per generator and all five duplicated benchmark prompts (149 clips). The second fetches both non-training clips of each of the 44 prompts with two published non-training variants. Together they yield 223 unique clips. `known_data.py` matches Amazon’s source IDs to the evaluation partition of AudioSet using a public, independently maintained media archive. It restricts to source durations of 9.8–10.2 s, sorts eligible IDs by SHA-256 and takes the first 96. The index provides byte ranges. It reconstructs inputs by source identity and requested shift. The encoding can differ from Amazon’s actual stimuli. The underlying media belong to their uploaders and the mirror is for noncommercial research. The SyncReward dataset and weights are Apache 2.0 with generator-specific terms for the outputs. [Original AudioSet metadata](https://research.google.com/audioset/download.html) · [Indexed AudioSet media](https://huggingface.co/datasets/11hu83/audioset20k/tree/cf8ad995500dcd8510deab0058ad561f5061b224) · [Amazon’s shift implementation](https://github.com/amazon-science/avgen-eval-toolkit/blob/9cf014ba2c02551f4494cae685607ca3b5328f43/mediadistortions/audiovisual_distortions.py)

## Rebuild SyncReward scores

Install FFmpeg on the path. Use a new temporary folder with the scripts and downloaded data, or move aside the saved `.jsonl` model outputs before regenerating. Each inference script resumes completed IDs. The Stage 2 checkpoint includes the frozen Stage 1 encoder. The released config and processor are sufficient to instantiate the architecture without downloading separate PE-AV weights.

```bash
pin=f29fbdc2bb2dd3d59644ffd3c60d207dd3e62615
curl -fL "https://codeload.github.com/WeChatCV/SyncReward/tar.gz/$pin" -o sync.tar.gz
mkdir -p upstream pe
tar -xf sync.tar.gz -C upstream --strip-components 1
python3.12 -m venv av-env
av-env/bin/pip install torch==2.15.0 torchvision==0.29.2 transformers==5.1.0 timm==1.0.26 av==19.0.2 safetensors==0.8.0 huggingface_hub==1.33.0 numpy pyyaml
weights=https://huggingface.co/Guan123/SyncReward/resolve/04bc7701da8d8466c7b3aa2dec22a2a5051e6f0a/syncreward-stage2/
curl -fL "${weights}model.safetensors" -o model.safetensors
echo '6c09263ac41d59baf78a181f17e4116128a337d70a03637886de3734450a32a2  model.safetensors' | shasum -a 256 -c -
processor=https://huggingface.co/facebook/pe-av-large/resolve/0d24878d4107d64bef49e53602fc34ce6f94f6d8
for f in config.json preprocessor_config.json processor_config.json video_preprocessor_config.json; do
  curl -fL "$processor/$f" -o "pe/$f"
done
export PYTHONPATH="$PWD:$PWD/upstream" HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
av-env/bin/python infer.py 20
av-env/bin/python infer.py -1
av-env/bin/python infer.py 10 --native
av-env/bin/python reference.py
av-env/bin/python knownsync.py
```

The main run uses 8 fps from a 4.75 s center window, 48 kHz mono audio, 18 segments of 0.5 s and a 0.25 s stride. The 2.625 s variant uses a 0.125 s stride for the same 18 segments. The native sensitivity follows original frame rates. The video encoder runs in FP16. The audio encoder and reward head run in FP32 because FP16 audio embeddings diverged from the FP32 reference. PyAV handles bilinear video resizing and FFmpeg handles audio decoding. Projected frame embeddings are reused across overlapping segments. `reference.py` uses the original segmentation and video processor with FP32 towers and head on four native-rate clips. Computation, decoder and hardware vary from the paper’s CUDA setup. [Model and checksum](https://huggingface.co/Guan123/SyncReward/tree/04bc7701da8d8466c7b3aa2dec22a2a5051e6f0a/syncreward-stage2) · [Training and evaluation code](https://github.com/WeChatCV/SyncReward/tree/f29fbdc2bb2dd3d59644ffd3c60d207dd3e62615) · [PE-AV config](https://huggingface.co/facebook/pe-av-large/tree/0d24878d4107d64bef49e53602fc34ce6f94f6d8)

## Rebuild Synchformer and audio-only controls

```bash
pin=b66668a1521d7567cc760e5544b2b5b53179b687
curl -fL "https://codeload.github.com/v-iashin/Synchformer/tar.gz/$pin" -o temporal.tar.gz
mkdir -p synchformer-src
tar -xf temporal.tar.gz -C synchformer-src --strip-components 1
root=https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/sync/sync_models/24-01-04T16-39-21/
curl -fL "${root}24-01-04T16-39-21.pt" -o synch.pt
curl -fL "${root}cfg-24-01-04T16-39-21.yaml" -o synch.yaml
md5 -q synch.pt
python3.12 -m venv time-env
time-env/bin/pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 transformers==4.38.2 timm==0.9.16 omegaconf einops numpy==1.26.4
export PYTHONPATH="$PWD:$PWD/synchformer-src:$PWD/synchformer-src/model/modules/feat_extractors/visual"
time-env/bin/python temporal.py
time-env/bin/python temporal.py --known
stats-env/bin/python edges.py
```

The AudioSet-trained Synchformer checkpoint MD5 is `54037d261253aad8bd8ba82cdd7e71a7`. Images are decoded at 25 fps with a 224 px center crop after resizing the shorter side to 256 px. The audio is 16 kHz mono converted to normalized log-mel spectra. Fourteen 640 ms segments spaced 320 ms apart span 4.8 s. Each output is a distribution over 21 offsets from −2 s to +2 s, step 0.2 s. The known-offset test uses identical central video frames for all ten shifted tracks. `edges.py` separately measures quiet periods at the edges of full reconstructed tracks. Rerun the four CPU analyses after regenerating model outputs. [Synchformer checkpoint table](https://github.com/v-iashin/Synchformer/tree/b66668a1521d7567cc760e5544b2b5b53179b687)
