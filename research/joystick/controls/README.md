# Joystick reference clips

Ten original, static low-poly dioramas each have eight pure camera movements. Each video is 384 × 216, 32 frames at 20 fps (1.6 s), H.264 4:2:0, silent, with a fast-start MP4 container. These clips supply known camera poses for the “What did the joystick do?” pilot. WorldReward motivates the distinction between a requested command and its visible execution in a generated clip. The references here are deterministic renders. [WorldReward paper](https://arxiv.org/html/2609.03952v1) · [WorldReward-Bench](https://huggingface.co/datasets/CodeGoat24/WorldReward-Bench)

## Build and inspect

Run these commands from this directory, using Python with NumPy and Pillow, a C++17 compiler (`clang++`), and FFmpeg with libx264 and ffprobe. The reference build used Python 3.12.13, NumPy 2.3.5, Pillow 12.3.0, Apple Clang 21.0.0 and FFmpeg 4.4.8. The build runs offline on the CPU. Use a fresh output folder for an independent rebuild.

```sh
python3 -B build.py /private/tmp/joystick/controls
python3 -B verify.py /private/tmp/joystick/controls
```

`manifest.json` is an array of `{id,path,action,scene,kind}` with paths relative to its directory. Each scene contains `left`, `right`, `turn_left`, `turn_right`, `forward`, `backward`, `tilt_up`, and `tilt_down`. All rows have kind `reference`. Give blinded readers only video pixels with a random presentation order and fresh neutral names. The manifest is in fixed action order for integration. The investigator’s `poses.json` describes the endpoint and initial camera height. The audit produces a scene index and `verification.json` with hashes, motion statistics and endpoint checks.

## Camera and depth

Coordinates are metres, x right, y up and z forward. The starting pose is at (0, scene height, 0) looking down +z. Per-action command vectors give [x translation, z translation, yaw radians, pitch radians]. Positive yaw looks right and positive pitch looks up. Rotation is about the optical center. All components interpolate from zero with the same smoothstep curve `3t² − 2t³`, where t runs from 0 to 1 over the 32 frames. Focal length is 300 output pixels, with a centered principal point and 2× supersampling. Geometry, lighting and shadows are fixed in world coordinates. Each scene uses an identical decoded starting frame across all actions. Constant quantization with zero lookahead avoids encoding the impending motion in that frame.

Yaw and pitch end at ±6°. Lateral distance is selected using each scene’s initial inverse-depth map so its mean horizontal pixel displacement equals that of yaw in the corresponding direction. The mean is 35.90 pixels over **all initially visible rays**, including points that later leave the view or become occluded. Visible-only flow and the flow fields themselves can differ. Forward and backward share a magnitude of 0.205 divided by mean inverse depth, capped at 1.25 m. All 80 scenes/actions have known sign and pose. There is no still class in this bank.

Clock Gallery and Moth Archive have narrow depth ranges. Their strafe/turn displacement fields differ by 5.16 and 4.88 pixels RMS at the endpoint. Tidal Quay has foreground posts and a distant horizon, giving 35.86 pixels RMS. The other scenes span 9.02–22.98 pixels. Scene content varies with depth, so differences between scenes are descriptive. Compare same-direction translation versus rotation **within** each scene, and report opposite-direction errors separately. Split by scene for generalization. Show one action per scene to each first-time reader and counterbalance actions across readers.

## Verification and limits

The audit decodes all frames, checks format and unique balanced manifest entries, verifies identical initial RGB pixels within each scene, and checks expected horizontal, vertical and radial motion signs. For each clip it tests all eight candidate endpoint warps using the initial depth and the known pose, rejecting occluded pixels. All 80 actual decoded endpoints have the smallest image error under their intended warp. This check has privileged geometry and establishes technical fidelity. The recognition measurements below evaluate the rendered clips using image-only model readers. All scenes are rendered procedurally, without third-party art assets.

## Eight-way recognition on the final 80 clips

Two separately launched GPT-6 Astra contexts correctly classified **80/80 (100%)** and **79/80 (98.75%)** motions. The existing fixed optical-flow rule classified **78/80 (97.5%)**. Every error confused a slide and turn in the same direction. With those two categories merged per direction, all three readouts scored **80/80**. The two model readers agreed on 79 clips. This is a known-motion calibration for one renderer and one model checkpoint. The clips are useful as checks that a viewer understands the task. The high model scores leave little room for demonstrating a human advantage on these renders. [Frozen choices, exact prompt and scorer](calibrate.py) · [Flow rule](../flow/baselines.py)

| Scene | Reader 1 / 8 | Reader 2 / 8 | Flow / 8 | Errors, actual → reported |
|---|---:|---:|---:|---|
| Atlas Room | 8 | 8 | 8 | |
| Citrus Arcade | 8 | 7 | 8 | Reader 2, turn left → slide left |
| Clock Gallery | 8 | 8 | 6 | Flow, slide left → turn left and slide right → turn right |
| Fern House | 8 | 8 | 8 | |
| Kiln Workshop | 8 | 8 | 8 | |
| Listening Loft | 8 | 8 | 8 | |
| Moth Archive | 8 | 8 | 8 | |
| Soda Counter | 8 | 8 | 8 | |
| Tidal Quay | 8 | 8 | 8 | |
| Winter Post | 8 | 8 | 8 | |

| True command | Reader 1 / 10 | Reader 2 / 10 | Flow / 10 |
|---|---:|---:|---:|
| Slide left | 10 | 10 | 9 |
| Slide right | 10 | 10 | 9 |
| Turn left | 10 | 9 | 10 |
| Turn right | 10 | 10 | 10 |
| Forward | 10 | 10 | 10 |
| Backward | 10 | 10 | 10 |
| Tilt up | 10 | 10 | 10 |
| Tilt down | 10 | 10 | 10 |

**Procedure.** Each reader saw every clip as a six-frame strip at zero-based frames 0, 6, 12, 19, 25 and 31, spanning the 1.6 s video. The [standard strip renderer](../readers/build.py) puts four rows on each JPEG sheet. Orders were separately shuffled with no duplicate scene per sheet and an opaque question number per row. Each reader viewed the 20 whole sheets once in order, recorded four forced choices before viewing the next sheet, and verified all 80 IDs. The prompt supplied the eight action definitions. Analysis used the exact rendered command for each item. On the first appearance of each scene, reader 1 scored 10/10 and reader 2 scored 9/10. These descriptive subsets have different actions. The full runs contain eight appearances of each scene.

**Blinding and scope.** Both readers were launched with `fork_turns="none"`. Both reported seeing surrounding study instructions about the design, action balance and parallax. Reader 1 also reported awareness of the planned flow comparison. They reported that the item keys, peer judgments and scoring feedback were hidden, and that they judged each row without using quotas. No other procedural deviations were reported. Both ran the same local model (`codex_alpha:gpt-6-astra:codex.alpha.abra`), in separate contexts, with unrestricted viewing time. The 160 decisions cover the same 80 items. Counts are exact on this fixed bank and give limited evidence about new scenes. Human comprehension, response time at playback speed, and how often people abstain remain open. Authentic generations can also deviate from their requested action, so an action mismatch on those clips has a different interpretation.

**Flow.** The comparison reran `references()` followed by `hard(features.mean(1))` on all final MP4s. The fixed rule aggregates four temporal windows, using three frames per window at width 192. Readers saw six frames at width 230. Treat the scores as two different observation protocols. Passing a constant placeholder command for every clip yielded the same 80 flow predictions. The six earlier calibration scenes scored 48/48 and the four later scenes scored 30/32. The perfect score on the shallow Moth Archive and the two misses on Clock Gallery show that low depth spread alone does not determine performance in these ten scenes.

**Reproduce the calibration.** Build and verify the controls above first. The first command restores both frozen responses per clip and recomputes flow. It emits both eight-by-eight confusion matrices for the readers, the flow matrix, scene totals, agreement and every individual prediction. `same_encoded_corpus` compares the video hashes with the evaluated bank. The second command builds the exact packets for inspection in a fresh output location. With new answer files in both reader folders, use `--read-packets` in place of `--build-packets`. The reader package uses SciPy, NumPy, Pillow and FFmpeg. The flow runtime used NumPy 2.5.4 and opencv-python-headless 5.0.0.93, available in the local cache at `/private/tmp/joystick/flow/libs`. On this runtime all 40 JPEGs, both prompts, both answer files and the scored JSON reproduced byte-for-byte. Raw choices are stored compactly in `ARCHIVED` in presentation order, with a digest of each ordered list of clip IDs.

```sh
PYTHONPATH=/private/tmp/joystick/flow/libs python3 -B calibrate.py /private/tmp/joystick/controls
python3 -B calibrate.py /private/tmp/joystick/controls --build-packets /private/tmp/joystick/check-packets
```
