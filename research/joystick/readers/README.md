# What did the joystick do?

A viewer watches two generated versions of one scene and **drags the clearer clip onto the movement they perceived**. A world-model developer knows the requested command. The destination of the drag would tell them whether the movement was recognizable, and the chosen clip would tell them which version communicated it more clearly.

We tested the information content of this response using a Codex vision reader. On 54 matched comparisons, it named the requested movement in **49/54** and picked the clip preferred by human judges in **38/54**. Among the 49 responses naming the correct movement, **35/49** also matched the human preference. The reader saw stills and answered in text. Human measurements cover the full-video preference. The drag interface, visitor performance, response times and incremental value of human responses await a pilot.

## What the benchmark measures

WorldReward-Bench holds the source image, caption and 23-token camera command sequence fixed across two generated videos. Three calibrated human annotators judged which video executed the directions and their order more faithfully over 184 frames (12.27 seconds). The release provides a majority verdict with adjudication. We evaluated whether automatic readings of 32-frame excerpts (2.13 seconds) predicted this full-video verdict. Agreement between a reader’s interpretation and the requested command can reflect both the generator’s execution and the reader’s perception. [Paper §3.7](https://arxiv.org/html/2609.03952v1#S3.SS7), [pinned dataset](https://huggingface.co/datasets/CodeGoat24/WorldReward-Bench/tree/4a4dae3c940f234944bd2151f17cfbb1bfab8049)

## Why we matched generator pairs

The initial sample contained 64 distinct source images from 507 eligible pairs, eight per starting command. We shuffled the label-free manifest with seed 192702. An analyst had inspected the first lines of upstream data, including some verdicts. Selection used only the manifest. A prior using the winning generator for each duo on 650 pairs from other source families picked **53/61** decisive human winners (86.9%). Ranking by the reader’s confidence in the intended motion reached 66.4%, close to the 65.9% expected after permuting verdicts within generator duo (one-sided p = 0.56).

We formed **27 blocks of two scenes**, each with the same generator duo and starting command and opposite human winners. A fixed preference based only on these shared properties scores exactly 50%. All 54 source families are distinct and disjoint from the initial 64. Their starting movements comprise 42 horizontal strafes or turns, eight forward movements and four tilts. From 120 feasible blocks, integer optimization maximized, in order, the number of disjoint blocks (27), exact command sequence matches (7), action-order matches ignoring duration (10) and trajectory-family matches (20). Counts overlap. Seed 192703 broke remaining ties. This deliberately selected sample tests cases where the preferred generator changes. We developed each follow-up after inspecting earlier results and reused the matched outcomes. [Source families](../source/README.md), [selection](design.py)

## Which response preserved the preference?

The table gives agreement with decisive human action verdicts. Equal predicted scores receive half credit. The initial sample includes three additional human ties. The scorer also reports strict three-way accuracy. Intervals below use 10,000 bootstrap resamples, sampling scenes within command initially and entire two-scene blocks in the follow-ups. They condition on the selected tasks and reader outputs.

| Ranking signal | Initial prefix, 61 decisive pairs | Matched prefix, 54 pairs | Matched three excerpts, 54 pairs |
|---|---:|---:|---:|
| Top movement matches the command | 62.3% | 54.6% | 58.3% |
| Top movement matches, weighted by a confidence bit | 65.6% | 61.1% | 63.0% |
| Three-level rounded command weight | 67.2% | 61.1% | 63.0% |
| All points assigned to the command | 66.4% | 70.4% | 68.5% |
| Largest weight on any basic movement | 68.9% | 66.7% | 72.2% |
| Apparent movement amount | 48.4% | 56.5% | 62.0% |
| Generator identity prior | 86.9% | 50.0% | 50.0% |
| Paired choice, intended movement hidden | — | **70.4%** | — |
| Paired choice, intended movement supplied | — | **71.3%** | — |

### Independent judgments

Each reader saw one candidate per scene. They allocated 100 confidence points across strafe left/right, turn left/right, advance/retreat, tilt up/down, stationary, other and unclear, and rated movement amount from 0 to 4. The top choice matched the command on 95/128 initial prefixes and 89/108 matched prefixes. Pooling strafe and turn in the same direction gave 92.9% agreement for matched horizontal commands.

On matched pairs, scoring each clip by whether its top choice matched the command gave **9 correct rankings, 4 incorrect and 41 ties** (54.6%, 95% interval 49.1–60.2%). Scoring by confidence points assigned to the command gave **37 correct, 15 incorrect and 2 ties** (70.4%, 58.3–81.5%). In 38 cases both top categories matched the command. Confidence ranked 26 correctly and 10 incorrectly, with two ties. Using the largest weight assigned to any basic motion reached 66.7%, within 3.7 points of using the intended command (paired difference −3.7 to 11.1). General motion clarity may explain much of the signal.

We synthetically recoded the same model beliefs in two ways. One rounded command confidence to 0, 0.5 or 1 at thresholds of 25 and 75 points. The other used the top choice plus one confidence bit, scoring 0 for a wrong choice, 0.5 for a correct choice below 75 points and 1 for a correct choice at or above 75. Both scored 61.1% on matched prefixes. The confidence bit gained 6.5 points over the top choice alone (0.9–12.0).

### Three brief judgments across time

All 54 matched cases had at least three constant single-axis runs lasting at least 32 frames. We took the first 32 frames of the first and last eligible runs, plus the intermediate run whose window center was closest to frame 92. Median starts were frames 0, 80 and 144. Later commands can differ between scenes in a block. We averaged all three scores per video, using six judgments per comparison. Categorical scores yielded 54.6%, 56.5% and 58.3% agreement individually and **58.3%** together (50.0–66.7%). The gain over the prefix was 3.7 points (−2.8 to 10.2). All six top choices matched their commands in 22/54 pairs.

### Choosing the clearer clip and naming its motion

The blind paired reader saw both prefixes and selected a clip and its movement on all 54 cases, with tie and unsure options available. Its preference agreed with the human verdict on **38/54 (70.4%, 57.4–81.5%)**, a gain of 15.7 points over separate categorical judgments (4.6–25.9). It equaled the point estimate from separate soft scores (paired difference 0.0 points, −13.0 to 12.0). On the 38 cases where both separate readers correctly named the command, the paired reader still picked 27 human winners.

The chosen clip’s movement matched the intended command exactly on 49/54 (90.7%, 83.3–98.1%) and in coarse direction on 53/54 (98.1%). Exact matches retained 35/49 human winners (71.4%, 57.7–83.7%). Filtering on the movement can change the mix of generators. An informed reader received the intended command and gave 38 correct, 15 incorrect and one tied ranking (71.3%). The two readers made identical choices on 49/54. Both picked 10/14 human winners in the seven blocks with identical complete command sequences.

## Reader protocol and limits

Readers saw frames at offsets 0, 6, 12, 19, 25 and 31, letterboxed to 230 × 144 pixels each. Ten separate agent contexts used visual inspection with unrestricted time. All packets hid generator names and human verdicts. Only the informed reader received the requested motion. The exact model checkpoint is unknown. Local readers received fresh contexts and reported seeing a broad study request. Generator-specific traits, including aspect ratios, were visible. [Prompts and rendering](build.py)

In each single-clip round, two contexts saw complementary candidates in independently shuffled orders, four clips per sheet. Initial assignment balanced left/right within command. Matched assignment preserved the reader for each generator within each block. The paired arms saw identical images in the same order, two comparisons per sheet. Seed 192706 assigned each generator consistently to A or B within a block, with 27 human wins per position. Each prompt had one reader, so reader differences contribute to the comparison. A human pilot could measure first-attempt completion, skips and ranking quality beyond these model baselines on fresh families with concurrent video playback.

## Reproduce

Use Python 3.10+, NumPy and SciPy 1.9+. Scoring reads `manifest.jsonl`, `scene_groups.jsonl` and `bench.jsonl`, rebuilds the randomized assignments and validates every response. Run from the repository root. [Source preparation](../source/README.md), [452 single-clip readings](responses.jsonl), [54 paired cases with both judgments](paired_responses.jsonl)

```sh
python3 research/joystick/readers/score.py /tmp/joystick/worldreward
python3 research/joystick/readers/paired.py /tmp/joystick/worldreward
```

To repeat the readings, install Pillow and FFmpeg. Build into fresh output directories. Give each leaf directory to a separate reader with the task of following its `instructions.md` and writing `answers.txt` there.

```sh
python3 research/joystick/readers/build.py /tmp/joystick/worldreward /tmp/joystick/single
python3 research/joystick/readers/build.py /tmp/joystick/worldreward /tmp/joystick/paired --paired
python3 research/joystick/readers/score.py /tmp/joystick/worldreward --packets /tmp/joystick/single --save /tmp/joystick/new-single.jsonl
python3 research/joystick/readers/paired.py /tmp/joystick/worldreward --packets /tmp/joystick/paired --save /tmp/joystick/new-paired.jsonl
```

Single-clip records include the source pair, side, zero-based start frame, confidence weights and amount. Paired records include the randomized A/B mapping, blind choice, perceived `action` and informed choice. If your interpreter uses `PYTHONSAFEPATH`, set `PYTHONPATH=research/joystick/readers` for these commands.

