# WorldReward-Bench source data

Each of 760 comparisons holds the source image, caption and 23 commanded camera actions fixed across two generators. Three calibrated annotators judged each complete pair with generator identities hidden and candidate order randomized. The release provides a majority verdict for action fidelity, appearance and motion, with an additional reviewer resolving three-way disagreements. The action verdict covers direction and temporal order over the full sequence. There are 365 left wins, 370 right wins and 25 ties. Individual votes, visitor responses, skips and response times are unavailable. [Paper, §3.7](https://arxiv.org/html/2609.03952v1#S3.SS7)

## Reproduce locally

Use Python 3.9 or later with `requests` and `ffprobe` from FFmpeg. From the repository root, run

```sh
python3 research/joystick/source/prepare.py /tmp/joystick/worldreward
```

The script retrieves the benchmark index, 1,520 generated MP4s without command overlays, and 760 associated source images. Media occupies 4.52 GB. It verifies the indexed SHA-256 for every file and uses `ffprobe` to check each video's frame count and frame rate. Reruns reuse verified files. The release declares Apache-2.0 on the dataset card. Source-image rights are described only at dataset level. Media stays in the specified cache. [Pinned dataset release](https://huggingface.co/datasets/CodeGoat24/WorldReward-Bench/tree/4a4dae3c940f234944bd2151f17cfbb1bfab8049)

All generated tables use `pair_id` as their join key. Paths are relative to the cache. The original `bench.jsonl` contains the answers.

| Generated file | Contents |
| --- | --- |
| `clips.jsonl` | One row per clip with side, video path and source image hash. Use the video pixels for blind recovery. |
| `manifest.jsonl` | One row per pair with shared actions, timing, two video paths, source-image path and hash, trajectory family, trajectory group and style. |
| `scene_groups.jsonl` | Exact source-image SHA-256 in `scene_id` and the reviewed scene family in `group_id`. Keep each `group_id` together when splitting. |
| `metadata.jsonl` | Generator, native width, height and frame rate for each side, for generator controls and transfer tests. |
| `labels.jsonl` | Full-pair `action`, `appearance` and `motion` verdicts, each `left`, `right` or `tie`. |

## Timing and interpretation

Every video has 184 frames at 15 fps, spanning 12.27 seconds. Token `actions[i]` covers zero-based frames `8*i` through `8*i+7`. Consecutive equal tokens form a sustained command. The release contains 246 distinct full command sequences with three to six sustained commands each. Translation uses `forward`, `backward`, `left`, `right` and diagonals. `camera_l` and `camera_r` encode yaw, and `camera_up` and `camera_down` encode pitch. A plus sign combines translation with rotation. [Upstream command definitions](https://github.com/CodeGoat24/WorldReward#action-tokens)

For an eight-way single-axis task on frames 0–31, the first four tokens must be identical and single-axis. This yields 507 pairs from 395 reviewed families. The first 32 frames cover 2.13 seconds of playback. Command recovery asks what input the generator received. Its actual camera motion may deviate, and human preference measures perceived execution across the complete pair. Short-window human accuracy requires a reader study.

## Source overlap

The 760 source images have 547 distinct SHA-256 values. The 1,520 videos have 1,514 distinct hashes, and all byte-identical copies share the same source hash. We pooled local SIFT feature matches across the 547 images, including a pass with horizontal reflections, and screened image pairs by perceptual hashes, thumbnail color patterns and caption similarity. We visually inspected 184 candidate comparisons. The first five sets in [scene_families.json](scene_families.json) have corresponding local features. The final three conservatively group visually similar views of a coastal compound, a forest tower and a lighthouse. Applying those eight decisions to the image hashes leaves 533 groups. Grouping is an assessment of visual overlap. The release omits the underlying environment identities.

All pairs compare different generators, covering 34 unordered combinations of nine generators. Native dimensions vary across five resolutions and correlate with generator identity. A generator-only comparison measures how much ranking accuracy can come from priors on the two generators. A split holding out a generator or generator pairing tests a different form of transfer from a source-family split.
