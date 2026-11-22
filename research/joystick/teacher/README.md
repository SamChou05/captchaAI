# Camera preference teacher

A teacher judges the same two generated clips and prescribed controls as the WorldReward-Bench human raters. Its label can replace the published preference on the same training pairs while holding the reranker, training cases and test scenes fixed. This experiment measures the value of a full-trajectory preference. A visitor to the short joystick game instead infers an undisclosed command from one clip. The two tasks elicit different labels.

## Sample and reader task

From the 391 training rows in the joystick ranking cache, NumPy's `default_rng(8271).choice(train_indices, 64, replace=False)` selected 64 pairs from 62 scene families, comprising 23 translation, 17 rotation and 24 compound trajectories. The builder reads only the ID and split arrays in `base.npz`, the command manifest and the video pixels. Training families are disjoint from development and test. The teacher comparison was added after development and primary test scoring, making downstream comparisons on those test scenes exploratory.

For each uninterrupted command, a panel shows the first, lower-middle and last frames of each original video beside the requested control and its start and stop times. Every panel spans all 23 command slots and both 12.27-second clips. Time intervals are rounded to hundredths of a second. Each clip contributes 9–18 stills in 3–6 intervals, resized directly to 192 × 108 pixels. The panels include every change of command, simultaneous commands and the last visible frame. A and B are independently shuffled for each reader with each original side first in exactly 32 pairs. Readers see a common protocol and opaque pair numbers. The key, generator identities and human verdicts stay outside the packet folders. Readers worked in separate Codex contexts with the default model and reasoning effort, using the image viewer. The exact model snapshot was unavailable. The repetitions measure variation across contexts of one model. The instructions restricted each reader to its own packet, and the judgments were frozen before joining the human labels. [Source release and split](../source/README.md), [action vocabulary](https://github.com/CodeGoat24/WorldReward#action-tokens)

The [reader instructions](protocol.md) ask which clip follows the shared sequence better, judging the type, direction and order of movement. A tie requires a lack of clear advantage. The published labels come from three calibrated humans, with another annotator reviewing any three-way split. Our teacher sees static samples, lacks the authors' calibration examples and can miss drift or reversals between sampled frames. It receives the first video frame for each clip with the timeline. The conditioning image and caption are omitted. Comparing 64 aggregate labels matches the number of supervised examples, with different viewing conditions and annotation costs. [Human annotation protocol, §3.7](https://arxiv.org/html/2609.03952v1#S3.SS7)

## Reproduce

Use the [source cache](../source/README.md) and `base.npz` from the ranking experiment in the original manifest order. The panel builder uses NumPy and OpenCV with FFmpeg support, tested with OpenCV 5.0.0. Choose a fresh destination to avoid mixing packets.

```sh
python build.py /tmp/joystick/worldreward /tmp/joystick/ranking/base.npz /tmp/joystick/teacher
```

Assign `reader1`, `reader2` and `reader3` to separate vision contexts. Each receives access instructions for its own directory, reads `instructions.md` and the 64 JPEGs, and writes `answers.txt`. Packet seeds are 9130, 9131 and 9132. Model judgments can vary between runs. The media, generated panels and key live in the external cache.

```sh
python collect.py /tmp/joystick/teacher /tmp/joystick/teacher/teachers.jsonl
```

The archived `teachers.jsonl` stores `pair_id`, `winner` and `votes` in the fixed sample order. Signed votes use +1 for the original left video, −1 for the original right video, and 0 for a tie, after undoing the per-reader A/B swaps. The votes are in reader order. The median gives the majority preference, assigning a tie in a three-way split.

## Direct agreement on the 64 training pairs

All three readers returned all 64 judgments. The aggregate preferred the original left video 27 times and the right video 36 times. The only tie was `wrb_0729`, where all three votes differed. The model protocol resolves this case to a tie, whereas the published human protocol calls for a fourth judgment.

Against the published human verdicts, the aggregate matched 54/64 (84.4%) with ties counted as their own class. The individual contexts matched 55, 55 and 52. Unanimous votes matched 50/56, and split votes matched 4/8. Agreement was 20/23 on translation, 15/17 on rotation and 19/24 on compound trajectories. The out-of-fold motion classifier's preference, based on the higher mean probability of the requested command across 23 slots, matched 53/64 (82.8%). On the 10 comparisons where the two automatic teachers differed, the vision model matched the human label five times and the classifier four. These counts describe the quality of the training labels. The separate reranking experiment evaluates transfer to held-out scene families.
