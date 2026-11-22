# Does learned camera pose improve video reranking?

**On 243 decisive test pairs, pose picked the human-preferred clip 202 times, optical flow 204 times, and their equal-weight blend 208 times.** The blend improved on flow by **1.65 percentage points [−1.58, +4.91]**. The estimate is compatible with a modest benefit or loss. Each method learns to recover the generator’s requested commands. The ranking question is which of two videos followed the same 23 commands more faithfully over 12.27 seconds. Human judgments enter the evaluation after the scores are computed. [Reranker](../ranking/README.md) · [WorldReward-Bench study](https://arxiv.org/html/2609.03952v1#S3.SS7)

## Development and test controls

| Full-clip score | Dev decisive, 109 pairs | Test decisive, 243 pairs | Test strict three-way, 254 pairs |
| --- | ---: | ---: | ---: |
| DA3-Large, thresholded pose changes | 93.5 | 189.5 | 184 |
| DA3-Small, mean probability of requested command | 92 | 202 | 185 |
| DA3-Large, fraction of slots with correct top command | 92.5 | 186 | 169 |
| DA3-Large, mean probability of requested command | 100 | 202 | 194 |
| Flow, same probability score | 97 | 204 | 199 |
| Equal mean of Large and flow scores | 100 | **208** | **203** |

The decisive columns award half credit for exact predicted ties and exclude human ties. Strict three-way includes the 11 human ties on test and calls a tie when the absolute margin is at most 0.01. This tolerance comes from the official geometry baseline and is uncalibrated for probabilities. Large’s decisive agreement was 83.13% [78.24%, 87.65%]. Relative to flow, the difference was −0.82 points [−5.35, +3.64]. Across all 760 pairs, strict three-way counts were 612 for Large, 612 for flow and 626 for their blend. These include the development set and out-of-fold predictions for the training set. The official paper reports 70.53% for DA3-Giant and 77.63% for WorldReward-9B on its three-way protocol. Our forest learns from commands in other benchmark scenes, which changes the comparison. [Official scorer](https://github.com/CodeGoat24/WorldReward/blob/135a3b38cd66e1d5426c3339af5c6320fb49be61/baselines/run_geometry.py) · [Published scores](https://github.com/CodeGoat24/WorldReward#results)

**Model selection.** The shared split has 391 training, 115 development and 254 test pairs, grouped by 533 reviewed source-scene families. On development clips, Large recovered 60.57% of requested action slots and Small 50.26%. We selected Large by this criterion and recorded the checkpoint decision and output hashes before inspecting pair-level human preferences. On test, the two models’ command accuracies were 58.97% and 49.46%, respectively. Flow reached 62.81%. Command recovery measures agreement with the generator input, which the generator can execute imperfectly. [Original pre-scoring lock](LOCK.json) · [Source split and annotations](../source/README.md)

## Six-frame windows and the reader panels

For a 2.13-second excerpt, the prediction is the apparent camera command. Its probability assigned to the requested command also serves as a score for the complete clip. The two columns for preference compare that score between the two generated candidates. The Codex scores come from archived model readers. Human preferences concern the full clips. [Reader protocol and blinding](../readers/README.md)

| Panel | Pose top command | Codex top command | Pose preference credit | Codex preference credit |
| --- | ---: | ---: | ---: | ---: |
| 64 pairs balanced across eight commands, opening | 106/128 | 95/128 | 41/61 | 40.5/61 |
| 54 generator-matched pairs, opening | 93/108 | 89/108 | 32/54 | 38/54 |
| Same pairs, middle | 91/108 | 83/108 | 39/54 | 39.5/54 |
| Same pairs, late | 89/108 | 83/108 | 42/54 | 37/54 |
| Mean of the three window scores | — | — | 39/54 | 37/54 |

On the balanced panel, pose improved command recognition over Codex by **8.59 [1.56, 15.63] points**. The preference difference was **+0.82 [−12.30, +13.93]**. Both videos can show the same readable opening move. The 54-pair panel counterbalances generator wins in 27 blocks. Moving from the opening to the last eligible sustained command improved pose ranking by **18.52 [7.41, 29.63] points** there. In a post hoc check on 331 eligible pairs outside both panels and their near-duplicates, the shift was **255/317 → 259/317** decisive preferences, or **+1.26 [−4.14, +6.80]**. The command can change between windows. These comparisons leave the best sampling time uncertain.

## How to use the comparator

- [pairs.csv.gz](pairs.csv.gz) has one row per pair, keyed by `pair_id`, with `group_id`, `split`, human action `preference`, and side-specific predictions. **Use `large_left - large_right` as the pose margin.** For the blend, average the pose and flow margins. Positive favors left. The `small`, `large` and `flow` columns with side suffixes are mean probabilities. Columns containing `hits` are counts out of 23. Keep `preference` out of the predictors. The companion ranking study also tests concatenating the pose and flow features before fitting a single forest, a different operation from averaging two scores.
- [windows.csv.gz](windows.csv.gz) contains 1,776 window predictions keyed by `pair_id,side,start`. It stores requested and decoded command codes and the probability of the requested command. The archived readers supply 452 observations on the two panels. The other 1,324 rows cover opening and late windows on 331 additional pairs. The latter use a separate fit within the eligible nonpanel cohort. [Reader records](../readers/responses.jsonl)
- The original lock records SHA-256 values for the temporary analysis files at selection time. The large arrays and model weights live outside the archive. The compact representations retain the per-side probabilities and counts needed by the scorer. WorldReward-Bench by Yibin Wang, Zehan Wang, Junshu Tang and colleagues supplies the pair IDs, commands and action verdicts. The source and DA3 checkpoints list Apache 2.0. [Pinned dataset](https://huggingface.co/datasets/CodeGoat24/WorldReward-Bench/tree/4a4dae3c940f234944bd2151f17cfbb1bfab8049) · [DA3-Small](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3) · [DA3-Large-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c) · [DA3 implementation](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) · [License text](../pilot/Apache-2.0)

## Method

DA3 sees only the RGB frames, resized to 224 × 140 with area interpolation and ImageNet normalization. The camera decoder reads features from the last backbone layer using the first view as reference. It estimates camera-to-world translation and quaternion. We compute successive displacements in local camera coordinates and yaw, pitch and roll in degrees, divided by elapsed frames. On an M5 Max using MPS, the original full and opening extraction across 1,520 clips took 132 s for Small (137 MB weights, FP32) and 260 s for Large (1.64 GB, BF16 backbone and FP32 camera head), excluding setup and downloads.

For full clips, frames 0,7,15,…,183 yield 23 intervals. The 30 features per interval are the six motion components, normalized motion, a three-interval smooth, previous motion and next motion. The shared command forest uses 80 ExtraTrees, depth 14, minimum leaf 10, and three internal folds for training predictions. The feature array is command-blind. The geometry control separately thresholds translation and rotation following the official scorer, here approximated over 23 intervals. Our pose and flow heads train on the same groups and labels. Inference over a full sequence allows future frames to inform earlier pose estimates. [Shared decoder](../ranking/commands.py)

Each short window gets an independent DA3 call with only six frames at offsets 0,6,12,19,25,31. The panel classifier learns from 670 eligible opening clips excluding both panels’ scene families, with a further five-fold group exclusion. Inputs are mean, median, standard deviation, first and last velocity vectors. A 96-tree class-balanced ExtraTrees model (minimum leaf 4) predicts eight pure commands. Later windows reuse the opening classifier. Selection of the DA3 backbone used the common development split. The matched panel was selected with preference labels to counterbalance generators. Pretraining overlap is unknown. Intervals use 10,000 paired bootstrap draws over source families or matched blocks, conditional on fits and selection. The benchmark supplies no physical camera trajectories or fresh human identifications of short commands.

## Reproduction

For offline scoring, run `python3 report.py` from this directory with NumPy and SciPy. It reads the two compact records and the sibling reader responses and prints JSON. A directory argument scores regenerated files.

To rebuild, prepare the source and flow caches and the flow-only `base.npz` as in the companion studies. Set `study_dir` to the directory containing `worldreward/`, `flow/` and `base.npz`. The extraction command fetches the pinned DA3 source and weights into the external work directory with SHA-256 checks and runs the camera branch locally. It defaults to Apple MPS. Use `--device cpu` or `--device cuda` on other machines. Numerical results can vary across backends. [Source preparation](../source/README.md) · [Flow extraction](../flow/README.md) · [Flow command scores](../ranking/README.md#reproduce)

```sh
pose_dir="$study_dir/pose"
mkdir -p "$pose_dir"
uv venv --python 3.12 "$pose_dir/venv"
py="$pose_dir/venv/bin/python"
uv pip install --python "$py" numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 torch==2.15.0 safetensors==0.8.0 opencv-python-headless==5.0.0.93 omegaconf==2.4.0 einops==0.8.2 addict==2.4.0 pillow==13.0.0 huggingface-hub==2.4.0 requests==2.34.2
for model in small large; do
  "$py" -B extract.py "$study_dir/worldreward" "$pose_dir" "$model"
done
"$py" -B fit.py "$study_dir/worldreward" "$study_dir/base.npz" "$pose_dir"
"$py" -B report.py "$pose_dir"
```

For the joint reranker, only the Large extraction is needed. The external `large_features.npz` provides `pair_id`, `side` and `full` (1,520 × 23 × 30). Pass `--pose "$pose_dir/large_features.npz"` to the companion `commands.py`. The fit script writes the compact evidence after computing all command predictions and then joining the human verdicts. The report evaluates the fixed preselected Large model.

**Validation.** We regenerated both encoders’ feature arrays from the original MP4s and checksum-verified checkpoints on MPS, matching all 1,520 clips and 878 additional Large windows exactly. After simplifying the extractor, we also reran its final command on 244 clips covering both reader panels and four additional pairs. The full refit produced byte-identical compressed records and report. We checked the pair scores against the locked arrays and all 1,776 window predictions to the archived precision (12 decimal places). Passing the regenerated Large features to the companion command learner reproduced its joint pose/flow output byte for byte, including its automatic 205/243 decisive test score. Ruff lint and formatting passed.
