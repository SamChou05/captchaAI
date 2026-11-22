# What motion does the camera show?

A fixed image-motion rule recovered the requested camera action on **48/48 initial rendered reference clips**, **30/32 additional renders from new scenes** and **746/1,014 generated prefixes** (73.6%, source-family bootstrap interval 70.5–76.6%). The same rule reached 85.1% on the generated prefixes when a sideways move and turn in the same direction counted together. On a generated clip the requested action is an input to the generator. A mismatch can arise from an unreadable output, a different movement, or a tracking error. The physical reference controls have known camera movement. Human judgments of the short clips are needed to establish perceptual difficulty. [WorldReward paper](https://arxiv.org/html/2609.03952v1) · [Pinned release](https://huggingface.co/datasets/CodeGoat24/WorldReward-Bench/tree/4a4dae3c940f234944bd2151f17cfbb1bfab8049)

## Brief motion and changes of direction

All generated-prefix comparisons below use the same 507 pairs from 395 reviewed source families. Their first four commands are identical and single-axis. This subset covers eight commands, with unequal frequencies. Each reference scene has eight actions, with 32 frames at 20 fps. Six scenes were available for calibration, followed by four additional scenes. The frames of a generated clip play at 15 fps.

| Observed duration | Requested actions recovered, fixed rule |
|---|---:|
| First 8 frames, 0.53 s | 734/1,014 (72.4%) |
| First 16 frames, 1.07 s | 755/1,014 (74.5%) |
| First 24 frames, 1.60 s | 756/1,014 (74.6%) |
| First 32 frames, 2.13 s | 746/1,014 (73.6%) |

Across 4,438 switches to a pure action lasting at least two slots, agreement rose from **62.8% to 68.7%** between the first and second eight-frame slots of that same command. The paired increase was 5.84 points (95% interval 4.60–7.09, 3,000 bootstrap draws over 432 source families). This makes switching a useful place to ask viewers *when* the motion became apparent. The measured delay combines execution and readout effects.

A kernel classifier fitted to the rendered controls recovered 45/48 actions with whole scenes held out. Its three mistakes were sideways moves identified as turns in the same direction. With these six scenes frozen for calibration, the kernel recovered 27/32 actions in four subsequently rendered scenes (clock_gallery, listening_loft, moth_archive and soda_counter). The fixed rule recovered 30/32. Both recovered all 32 coarse directions. These are held-out scenes from the same renderer, with camera movements chosen to match horizontal displacement across yaw and strafe. Fitting on all 48 controls and applying the classifier to the generated prefixes gave 763/1,014 (75.2%), an increase of 1.68 points over the fixed rule (95% interval −0.41 to +3.84). It uses simulated labels only. Neither script reads human preferences. A full-pair preference judgment covers 12.27 seconds and includes direction, strength, and temporal order. It supplies a separate target for testing whether perceptual labels add value beyond the flow measurements. [Benchmark protocol](https://arxiv.org/html/2609.03952v1#S3.SS7)

## Inputs and outputs

Prepare the [source cache](../source/README.md) first. Scripts use the pair manifest, original MP4s, and reviewed scene groups for uncertainty. The features omit generator identity, scene identifier, side, caption, file resolution, encoding metadata, and all human judgments. The pair ID and side are join keys. Compression and scene appearance can still affect tracking. Keep entire source families together when fitting inverse dynamics. For a command-blind model use **only the features matrix in slots.jsonl**. The alignment matrix explicitly uses the requested action.

| Output | Contents |
|---|---|
| schema.json | Ordered slot, alignment and aggregate column names. |
| slots.jsonl | 1,520 rows in pair-manifest order, left then right. Each row contains pair_id, side, features[23][46] and alignment[23][8]. Row i in each matrix corresponds to actions[i]. |
| features.jsonl | One row per clip with pair_id, side and a features dictionary. Each of the 54 fields has a mean and standard deviation across slots. Includes command alignment. |
| baselines.jsonl | Per-clip scores in a features dictionary. The primary simple alignment measure is moving_alignment. Also includes raw field cosine, a speed-only control, temporal scores, scores at switches and during sustained motion, and reference-calibrated scores if available. |
| margins.jsonl | Pairwise differences in left_minus_right. Positive favors left, negative favors right, zero is an exact tie. Score magnitudes are uncalibrated. |
| initial.jsonl | Requested action and fixed-rule readout for each eligible prefix. With controls, includes the predicted action and normalized class scores. |
| controls.jsonl | Four command-blind slot vectors per rendered control, with clip and scene IDs and its known movement. |
| diagnostics.json | Full confusion matrices, class order, counts, macro accuracy, collapsed-direction accuracy and clustered intervals. |

### Measurements

Each slot uses source frames 8i+0, 8i+3 and 8i+7, avoiding cross-command boundaries and later frames. Decode and verify the complete sequence, resize to width 192 preserving aspect ratio, then track up to 100 corners on each of the two within-slot segments with pyramidal Lucas–Kanade. Reject out-of-frame correspondences and round trips exceeding 1.5 pixels. Pool both sets of retained velocities, each divided by its own frame interval. Coordinates are centered and expressed in half-widths, with x right and y down. Velocities are percent image width per source frame. Robust fits use ridge and one residual-weighted refit.

- Quality includes mean track count per segment, retained fraction, forward/backward error in resized pixels, patch error in intensity units and spatial spread. Retention had a median of 95.5% and a tenth percentile of 72.5%. There were 48/34,960 slots with fewer than four pooled tracks. Their quality indicators remain available and other fields are zero-filled. Scores include them in their denominators.
- Observed motion includes signed mean velocity, magnitude and scatter, coherence, directional fractions, center/edge/top/bottom means, subwindow changes, and grayscale intensity change. The affine fit supplies center drift, expansion, roll and shear. A projective fit adds quadratic terms consistent with yaw and pitch. A rotation-only fit supplies horizontal and vertical velocities and per-axis residual scatter. The latter is a parallax proxy. Moving objects, uncertain focal length and depth variation can alter it. Absolute 3D camera displacement is underdetermined.
- Alignment projects observed flow onto static-scene fields for strafe right, advance, yaw right and pitch up. Camera motion to the right moves the scene left, forward expands it, and upward pitch moves the scene down. Fields for compound commands are added with unit component weights. The eight scores cover cosine, projection, relative residual after a nonnegative amplitude fit, fraction of points with positive dot product, and four signed component projections. These assumptions approximate mixed moves and unknown depth. [Token definitions](https://github.com/CodeGoat24/WorldReward#action-tokens)
- The fixed rule chooses the dominant of horizontal motion, vertical motion, or expansion scaled by 0.55. For horizontal motion a rotation-fit residual below 30% of mean speed selects yaw. These are fixed heuristic choices. The reference classifier fits an eight-class Gaussian kernel ridge model to eleven normalized geometry features. It averages scores across slots for a clip. The pairwise moving_alignment weights each slot cosine by speed / (speed + 0.05). Sequence scores further compare exact timing with shifted requests. Reference scores measure the mass assigned to the requested components and the signed excess over their opposites. None uses a human-fitted tie threshold.

## Reproduce

Tested on Python 3.12, NumPy 2.5.4 and opencv-python-headless 5.0.0.93. Run from this directory with the local cache. For calibration, supply the renderer’s manifest.json and 32-frame MP4s, including the six calibration scenes named in baselines.py. Any newer scenes are reserved for testing. With no manifest at the requested control path the script runs the fixed baselines only. Use separate output directories if comparing control sets.

```sh
export VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python3 extract.py --root /private/tmp/joystick/worldreward --out /private/tmp/joystick/flow
python3 baselines.py --root /private/tmp/joystick/worldreward --out /private/tmp/joystick/flow --controls /private/tmp/joystick/controls
```

Two full extractions with different worker counts reproduced slots.jsonl, features.jsonl and schema.json byte-for-byte. All 1,520 clip joins and aggregates passed. Substituting a different command sequence for four redecoded clips preserved the raw features exactly and changed the alignments. The slots SHA-256 was `a31a2706e2575af4a5f1b06ab28b6c038f99296324069426e41d8ff570237472` on this runtime. All reports above use motion or command labels. The processing path is independent of the annotated verdict table.
