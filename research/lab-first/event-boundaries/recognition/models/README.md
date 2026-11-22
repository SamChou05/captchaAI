# Action recognition on a fixed grid of short video windows

**At the same 16-frame budget, MViT-V2-S recognized 212/258 actions using frames spread across four seconds and 207/258 using the middle second. R3D-18 recognized 149/258 and 164/258, respectively.** These are the unselected baselines for the parent event-boundary experiment. Each model produced predictions for all nine one-second candidates and the four-second control on the canonical 261 clips. The three short clips have clamped grids. Sampling and inference used video pixels and timing metadata. The action label was used for auditing and scoring after prediction. Human boundary marks were withheld. [Summary, including all 261 and each center](summary.json)

| Model on 258 full-span clips | Average top-1 across nine narrow views | Middle second top-1 | Four-second spread top-1 | Middle second top-5 | Four-second spread top-5 |
|---|---:|---:|---:|---:|---:|
| R3D-18 | 58.6% | 63.6% | 57.8% | 81.4% | 81.4% |
| MViT-V2-S | 76.2% | 80.2% | 82.2% | 96.1% | 97.3% |

The first column averages individual decisions and corresponds to selecting one window uniformly at random. The table uses all **400** output classes and the original Kinetics clip-level target for each window. A one-second window can omit the action that earned the longer video its label. Accuracy here is weighted by clip in a 49-category subset. The within-model comparison fixes input frame count and spatial resolution. The architectures differ in spatial resolution and usual temporal sampling. The parent study evaluates how a boundary-based selection rule changes these baselines.

## Source and timing audit

All 261 YouTube IDs, segment start/end times and labels match the official Kinetics-400 validation CSV (19,906 entries). The original training and test lists (246,534 and 39,805 entries) contain zero selected YouTube IDs. Each target maps exactly to one torchvision label after replacing underscores by spaces. The two checkpoints share the same ordered class names. All 261 local media hashes are unique. Our audit covers source identifiers in the public K400 splits. It leaves perceptual duplicates under different IDs and possible validation-based model selection unresolved. [Official download script](https://github.com/cvdfoundation/kinetics-dataset/blob/main/k400_downloader.sh) · [Split verification](grid.py)

The frozen input roster is `available.json` with SHA-256 `a8193a3a25ef89fefc819501d84e0bd23488ad3aacda7aacbee6739b0c36c76c`. The updated roster removes `RUaFUkncgac`, `iE1c5S_c5wY`, `m6RF5r3I8dA` and `kbGFPjosR2o`. Decoding reproduces all 68,908 expected frames for the 261 retained videos. All presentation timestamps start at zero. The maximum discrepancy between the manifest duration and the final timestamp plus one frame period is 0.664 ms. Source durations range from 2.236 to 10.080 s. [Frozen sampling grid](grid.npz)

- **Narrow views, columns 0–8.** The centers are equally spaced from `max(0.5, duration/2 − 2)` to `min(last_pts − 0.5, duration/2 + 2)`. Each view samples 16 timestamps from `center − 0.5` to `center + 0.5` inclusive at 15 Hz. On the 258 full-span clips the centers are exactly 0.5 s apart, and column 4 is the clip midpoint. The two extreme windows reach 0.5 s beyond the central four-second region.
- **Uniform view, column 9.** The 16 timestamps span `max(0, duration/2 − 2)` to `min(last_pts, duration/2 + 2)` inclusive. This covers four seconds for the 258 long clips (3.75 Hz). Short clips `CXPpgR3wSGg`, `dWoqP1eAIig` and `nd9oT-s_ISI` use their available span.
- **Actual frames.** Choose the nearest presentation timestamp, favoring the earlier frame on a tie to the nearest nanosecond. All samples lie within the footage. Native rates range from 6 to 30 fps. Twelve clips have repeated source frames within a narrow view owing to their native rate. All spread-out views have 16 distinct source frames. The mean absolute sampling error is 4.94 ms and the maximum is 66.67 ms. Both models use exactly the saved indices.

## Checkpoints and precision

Both models are frozen `KINETICS400_V1` classifiers. We decode RGB24 with PyAV and use the weight objects’ official transforms, including their normalization. R3D resizes to 128×171 and center-crops 112×112. MViT resizes the shorter side to 256 and center-crops 224×224. The published K400 evaluation uses five clips per source. R3D uses 16 frames at 15 Hz, MViT 16 at 7.5 Hz. Here each prediction consumes one view. The narrow sampling matches R3D’s usual rate and doubles MViT’s usual rate. The spread-out control has a lower rate than either recipe. [R3D model and weights](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.video.r3d_18.html) · [MViT model and weights](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.video.mvit_v2_s.html) · [MViT training configuration](https://github.com/facebookresearch/SlowFast/blob/main/configs/Kinetics/MVITv2_S_16x4.yaml)

The two-thread CPU MViT trial took about ten seconds per video for ten predictions. We used single-thread decoding, two torch CPU threads and local MPS inference. R3D used float32 and batches of five views. MViT used float16 and batches of two, converting logits to float32 for storage. R3D top-1 matched a two-thread CPU float32 reference on 40/40 views, maximum absolute logit difference 0.000025. MViT matched on 99/100 top-1 decisions and 100/100 top-5 **hits**. The difference was a near tie on `-hjrLwuG7A0`, view 7, where CPU float32 chose the target. Maximum absolute logit difference across the 100 views was 0.0212. Both models' repeated MPS inference on two clips reproduced all scores exactly. The cached frame transform matched applying the official transform independently to all ten views of a test clip. Independent grid generation and the compact summary reproduced byte-for-byte. [Inference script](predict.py)

## Files and reproduction

The full [R3D logits](/private/tmp/lab-first/event-boundaries/recognition/models/r3d.npz) and [MViT logits](/private/tmp/lab-first/event-boundaries/recognition/models/mvit.npz) reside in the working directory. Fields are `ids[261]`, `targets[261]`, `times[261,9]`, `logits[261,9,400]` and `uniform_logits[261,400]`. The timestamps are clip-relative seconds. The grid includes category names, original YouTube segment offsets, checksums, duration, frame counts, target times (`sample_times`), decoded times (`actual`) and frame indices (`indices`). The last three arrays have shape `[261,10,16]`.

Compact outputs preserve IDs, targets, center times, ranked class indices `top5[261,10,5]`, and `hit1`, `hit5`, `p_true`, `confidence` and `entropy` with shape `[261,10]`. The last column is the uniform view. `p_true` and confidence are softmax probabilities over 400 classes, and entropy uses natural logarithms. Ties in rank favor the lower class index. The two compact files total 92 KiB. [R3D statistics](r3d_compact.npz) · [MViT statistics](mvit_compact.npz) · [Packing and audit](compact.py)

Run `python -B compact.py` in this directory with NumPy to reproduce the summary. For full inference use the parent data directory, with `available.json`, `clips.jsonl` and `videos/<id>.mp4`. Set `DATA` to its absolute path. The grid script verifies pinned official CSV checksums. The predictor verifies model and media checksums. To reuse the archived grid, copy it to scratch in place of regenerating it. We used Python 3.12, torch 2.15.0, torchvision 0.29.2 and PyAV 19.0.2 on Apple silicon.

```sh
src="$PWD"
scratch=$(mktemp -d)
cd "$scratch"
export PYTHONPATH="$src"
python -B "$src/grid.py" "$DATA"
python -B "$src/predict.py" r3d "$DATA/videos" --device mps --batch 5
python -B "$src/predict.py" mvit "$DATA/videos" --device mps --batch 2 --half
python -B "$src/compact.py" --pack > summary.json
cmp summary.json "$src/summary.json"
```
