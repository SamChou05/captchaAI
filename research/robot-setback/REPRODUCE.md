# Reproduce the robot setback study

Extract the bundle into a new temporary directory. Run the commands below from its `robot-setback/` subfolder. The restored assets and models stay there or in the cache path you specify. The pinned videos and full annotations retain the upstream terms. [License status](https://huggingface.co/datasets/InternRobotics/VLAC-Cut-Benchmark/blob/fd312e11643bfd7d747a76cad57f0330c4cc0ec0/LICENSE)

## Fast replay with the existing local cache

The working inputs on this Mac are in `/private/tmp/robot-setback`. Python 3.12, NumPy 2.3.5 and SciPy 1.18.1 reproduce the fits from the extracted archive.

```sh
export SETBACK_INPUTS=/private/tmp/robot-setback
python3 analyze.py --check
python3 native_pairs.py --check
python3 verify.py
python3 vision/confidence.py --check
```

The cache supplies the original labels, mapping, and three feature files. The archive supplies the frozen automated choices. The full training script uses 50 nested draws, seed 20261119, and 2,000 object-cluster bootstrap resamples. `verify.py` checks the exact kernel update against a separately optimized primal squared-hinge objective. `native_pairs.py` independently recomputes the 16-tap update on the released model and checks the result. Inspect `DESIGN.md` for the sequence of planned and exploratory analyses. A provisional Event2Reward run supplied the same clip’s last frame as its goal. We discarded that run after checking the upstream inference protocol. All reported Event2Reward results use an independent successful goal and five causal frames separated by 0.1 s. [Upstream inference contract](https://github.com/niejunnan25/Event2Reward/blob/bef10250d927dde90f4aa29b283edf7db7864d74/docs/inference.md)

## Rebuild footage and pilot from the public release

Prerequisites are Python 3.12, curl, FFmpeg and ffprobe with AV1 decoding. Tested FFmpeg 4.4.8. The examples use uv to create isolated local environments. The fetcher retrieves four annotation JSONs and 80 exact MP4 members by HTTP byte range, about 671 MB together. An existing cache with matching hashes can be reused by passing its path to `--cache`. The selector is frozen in `data/sources.jsonl`. Researcher-side filenames may reveal quality. The viewer exposes opaque IDs.

```sh
unset SETBACK_INPUTS
uv venv --python 3.12 .pilot
uv pip install --python .pilot/bin/python Pillow==12.3.0 numpy==2.3.5 scipy==1.18.1
.pilot/bin/python data/fetch.py --cache ./cache --out data
.pilot/bin/python pilot/frames.py data/clips.jsonl --out pilot --smooth
.pilot/bin/python vision/recurrence.py --check
```

Open `pilot/index.html` for the matched 16-sample run, or `pilot/motion.html` for the 91-frame smooth preview on eight clips. See `pilot/PILOT.md`. The normal viewer draws an eight-clip block. Choices stay in tab memory until the observer explicitly saves a JSON file. The testing sources in `pilot/` cover consent, rendering, interactions and export. `vision/codex.jsonl` is the original single-pass record. A fresh reader is a new experimental replicate. See `vision/METHOD.md` for the blinded procedure.

## Rebuild DINO features and the primary experiment

```sh
uv venv --python 3.12 .dino
uv pip install --python .dino/bin/python torch==2.15.0 transformers==4.57.6 torchvision==0.29.2 Pillow==13.0.0 numpy==2.3.5 safetensors
.dino/bin/python weights.py dino ./dino
.dino/bin/python features.py --config dino/config.json --weights dino/model.safetensors
.pilot/bin/python analyze.py --dino-only --check
```

The primary study can use the archived automatic training timestamps. DINO inference is CPU-only, extracts L2-normalized 384-dimensional CLS vectors and stores float16 arrays. The training grid uses the actual viewed JPEG crops. The held-out features use native anchor images decoded from the MP4s, resized and JPEG-encoded with the same settings. The learning algorithm receives current and start-relative features. The analysis checks that object groups are disjoint. [Pinned DINOv2-small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)

## Rebuild the released-model comparisons

The weights occupy about 9.1 GB. This run used the local Mac GPU. The upstream package pins torch 2.8, which produced an MPS boolean indexing error on this hardware. Upgrading torch and torchvision inside the isolated environment resolved it. For another supported device, supply `--device cpu` or `--device cuda:0`. Numeric differences across devices, decoders and software versions may affect near-ties. `--check` compares the published aggregate values tightly. Run without it in a separate folder to record a new hardware-specific result.

```sh
uv venv --python 3.12 .reward
uv pip install --python .reward/bin/python https://github.com/niejunnan25/Event2Reward/archive/bef10250d927dde90f4aa29b283edf7db7864d74.tar.gz
uv pip install --python .reward/bin/python torch==2.15.0 torchvision==0.29.2 numpy==2.5.4 Pillow==12.3.0
.reward/bin/python weights.py reward ./event_weights
PYTORCH_ENABLE_MPS_FALLBACK=1 .reward/bin/python reward_features.py event_weights --device mps
PYTORCH_ENABLE_MPS_FALLBACK=1 .reward/bin/python reward_features.py event_weights --device mps --first-pairs
.pilot/bin/python analyze.py --check
.pilot/bin/python native_pairs.py --check
.pilot/bin/python verify.py
```

The extractor obtains the final frame of the other successful execution in the same task/object/view pair as a goal reference. It queries the training grid and the native test anchors. A separate pass queries the first native decline’s two training anchors. Both arms use historical offsets of 12, 9, 6, 3 and 0 frames at 30 fps, repeating the initial frame as needed. Each per-item cache is intended for a fixed version of model, media and extraction code. The trend head selected zero training events. The 10-point potential-drop rule selected 20. They are reported separately. The latter already satisfies the tap-only inequality in the frozen model by construction, so it produces a zero update in that arm.

## Evaluate future ordinary responses

Use opted-in training runs from one presentation mode per comparison. Export a consensus or a single observer’s votes using the pilot helper. The second command fits the same episode subset for all arms and scores on the fixed 40 held-out clips. It requires the reconstructed inputs and DINO features. Supplying the reward features also enables the frozen-model residual comparison. On this Mac, `SETBACK_INPUTS=/private/tmp/robot-setback` can supply those files.

```sh
python3 pilot/responses.py --folder pilot --report quality.json run1.json run2.json > votes.jsonl
python3 ordinary.py votes.jsonl > ordinary_results.json
```

Use actual exported filenames. `--first-only` on the response helper restricts each observer to their first tray. Report the number of individual decisions separately from the number of distinct clips when using consensus. Inspect uncertainty, skips, agreement and time. A repeated reader may provide correlated responses. The initial evidence contains zero ordinary pilot users.
