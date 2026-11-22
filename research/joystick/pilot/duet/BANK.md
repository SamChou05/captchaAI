# Duet with two samples from one model

Can a person who sees two seconds of motion pick the sample that someone else prefers after watching both complete clips with the camera instruction? This bank keeps the conditioning image, prompt and named generator fixed within each pair. It contains 64 different conditioning images, with 16 pairs for each of pan left, pan right, tilt up and tilt down. The VBench release identifies the generator as Wan2.2-I2V-A14B without prompt optimization. Each pair uses two different published sample indices. The original generation seeds and exact weight hashes are unverified. [VBench samples at the pinned revision](https://huggingface.co/datasets/Vchitect/VBench-I2V_sampled_video/tree/d1977eff951fad22ac7ac11059f6939f570a78eb), [VBench camera prompts](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_i2v/vbench2_i2v_full_info.json)

## Open the local study

Open the viewer for a random assignment, or use the coordinator links for balanced sessions. Both work offline from the persistent cache. [Open Duet](/Users/samchou/.cache/captcha-research/joystick-wan64/index.html) · [Coordinator links](/Users/samchou/.cache/captcha-research/joystick-wan64/session-links.txt)

For short clips, drag the clearer clip onto the camera move you saw, or tap the clip and then the move. For full clips, read the requested move, play both clips, then choose A, B, equally faithful or neither. Both tasks offer replay, uncertainty and skip.

## Build locally

Use Python 3 and FFmpeg with libx264. To fetch the inputs once, run `python3 research/joystick/same-model/prepare.py /private/tmp/joystick/same-model` with the Python `requests` package installed. The build works offline with the resulting `bank64.json` and `media64/`. The command below creates the persistent viewer from the project root. For another build, choose a fresh output folder to preserve prior assignment links. All playback assets live in the output folder.

```sh
python3 research/joystick/pilot/duet/build_bank.py \
  /private/tmp/joystick/same-model /Users/samchou/.cache/captcha-research/joystick-wan64
```

The builder verifies the pinned manifest and all 128 source checksums. It fits each frame into a 360 × 216 panel with padding, then encodes A and B side by side in a single silent H.264 stream at 16 fps. The full clip contains frames 0–80 (5.0625 s). Copying the first 34 packets yields frames 0–33 (2.125 s). The builder checks decoded pixels and frame times against the full version for every prefix. Catalog hashes identify the exact renditions. The scene key hashes the source image filename. Media and the shared Duet interface live together in the output folder.

## Read the responses

The coordinator uses `session-links.txt` from the output folder. Append each listed relative address to the folder's absolute `file://` URL. Give the next unused link to each participant, in line order. The 16 shuffled links cover both arms of eight packets exactly once. Each packet contains eight pairs, two per requested direction. The link's random code fixes the arm and packet on repeat visits. Give each person one link and count one session per code. A complete block gives one independent response per arm per pair. Estimating rater agreement within an arm requires additional blocks with different participants. A fresh build generates a fresh block.

In the short arm, the participant chooses the clearer sample and names its perceived move with the request hidden. A different participant in the full arm sees the request and rates faithfulness. Join exports by catalog version and pair ID. In `originalSource`, `left` and `right` correspond to bank A and B even when the viewer swaps the displayed positions. Compare sample selections on pairs receiving a decisive choice in both arms. Report coverage over all assigned pairs, including counts of ties, neither, uncertainty, skips and interruptions. Naming the requested move measures command agreement. Human ease and ranking value require participant data.

## Media provenance

Joining `bank64.json`’s `image` to `file_name` in VBench’s official `i2v-bench-info.json` identifies 64 distinct Pexels source URLs for the conditioning images. The Wan model card specifies Apache 2.0 for its models. Redistribution terms for the sampled-video collection are unverified, so the project provides the local builder and keeps derived videos in the external cache. [VBench image metadata](https://drive.google.com/file/d/1zmWs_m_A4q6YgTZwIZ230jW0ttknlGJA/view), [official metadata download script](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_i2v/download_data.sh), [sampled-video dataset card](https://huggingface.co/datasets/Vchitect/VBench-I2V_sampled_video), [Wan model card](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B#license-agreement)
