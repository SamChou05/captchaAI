# Where did the robot lose progress?

[Play the matched pilot on this Mac](/Users/samchou/.cache/captcha-research/robot-setback/index.html) · [Play the smooth preview](/Users/samchou/.cache/captcha-research/robot-setback/motion.html) · [Download the reproducible study](robot-setback.zip)

**I’d hold off on collecting these taps at scale.** A modern vision reader found 17/20 held-out setbacks and correctly cleared 20/20 controls. Timing was harder, with 13/20 predicted time bins overlapping the first annotated decline. A lightweight progress model gained **0.14 percentage points** over an equal-budget automatic timestamp source (95% interval −0.29 to +0.54). The strongest result came from the frozen robot reward model. Updating its readout with the human-derived timestamps reduced performance. First-time human accuracy, speed, and agreement remain open.

## What one response means

Watch a four-second replay of a real robot doing a stated task. Pick the first numbered frame showing undone progress, or choose **No setback**. A failed grasp can count even if a later attempt succeeds. A routine pause is fine. The opt-in player supports replay, **Can’t tell**, skip, and local export. The potential lab use is a negative progress relation at a moment hidden by a successful final outcome.

We selected 40 pairs of real ARX executions from the public Video Progress Benchmark. Each pair shares a task, object, destination, collection and view. Both finish at 100% annotated progress. One contains a decline and recovery. For example, a flashlight drops back onto the table before the robot picks it up again. The release provides 904 sparse human-scored keyframes across these 80 clips. We compressed each first decline to the first displayed sample at or after the lower-scored anchor. **This is a proxy for a tap.** The authors’ annotators marked progress with optional kinematic assistance. Their scores establish an interval of net loss. The first visible instant and inter-rater agreement are unresolved. Only 1/20 held-out positives has substantive text corroborating the physical event. [Public data](https://huggingface.co/datasets/InternRobotics/VLAC-Cut-Benchmark/tree/fd312e11643bfd7d747a76cad57f0330c4cc0ec0) · [Annotation protocol](https://arxiv.org/html/2607.09776v2#A1.SS2)

## What the models saw

The blinded Codex reader and a fixed pixel-recurrence rule received the same 16 ordered samples per clip. The reader saw the goal and a contact sheet, with labels and original timing hidden. The heuristic flags a substantial return toward a previous image. On the 40 held-out episodes, presence accuracy was **37/40** and **26/40**, respectively. Of the 20 positive clips, Codex matched the lower-anchor slot on 7, came within one slot on 16, and overlapped the declining interval on 13. The heuristic overlapped 1. A bin spans the time from the previous sample to the chosen sample. The median held-out reference interval was 0.87 s. Across both splits five declines fell entirely between displayed frames. Native video review found a missed grasp already visible at a preceding higher-scored anchor and a monotone-scored clip with a visibly misplaced grasp. Duration alone identified the regressive member in 18/20 held-out pairs. The downstream test focuses on **direction within clips**.

## Does the label improve a reward model on new objects?

Train on 40 clips from nine object groups. Evaluate on 40 clips from 13 disjoint groups, with fresh task instructions and recording sessions. All arms get the same successful outcomes. Across 50 matched draws, request one mark or none for each of 16 training clips (8.22 positives on average). A mark encourages the progress potential to decrease from the previous sample. Evaluate the direction of change at adjacent original keyframes, including all 31 held-out declines. The score averages recall for advances and declines equally. Intervals resample the 13 held-out object groups and condition on the training set. [Full results at 4, 8, 16 and 40 labels](results.json)

| Supervision for DINOv2-small progress readout | Balanced direction |
|---|---:|
| Start and successful end | 54.06% |
| Add weak elapsed-progress training targets | 54.74% |
| Add 16 source-derived taps to elapsed targets | **55.73%** |
| Same marked clips, shuffled times | 54.93% |
| 16 blinded Codex labels | 54.54% |
| 16 pixel-recurrence labels | 54.08% |
| 16 labels from the first 10-point Event2Reward decrease | **55.59%** |

The source gain over elapsed targets was +0.99 points [−0.68, +3.48]. Rounding to the nearest sample instead gave 54.53%. Replacing 16 of 40 automatic Event2Reward marks with source marks changed the score by −0.74 points [−1.92, +0.39]. The schedule and timestamp convention matter at this effect size.

**The released Event2Reward Stage2 model scored 72.74%** with an independent goal image and five causal observations at 10 Hz. An exploratory tap-only residual update reached 61.13% with source taps, a change of −11.61 points [−19.02, −5.89]. Using the two exact human anchor states reached 62.17%. Endpoint-only recalibration also hurt, reaching 47.13%. These results limit the case for this particular update. The original paper reports improved robot policy learning with a richer combination of temporal and event supervision. Our measurements concern offline progress estimates. [Native-pair diagnostic](native_pairs.json) · [Event2Reward paper](https://arxiv.org/abs/2610.39212) · [Pinned released model](https://huggingface.co/niejunnan25/Event2Reward-Qwen3.5-4B-Stage2/tree/eda6f94fd35673777517cafbe5640fd8d3f8748b)

The next useful check is agreement on the **first** clip among consenting new observers, using an independent frame-by-frame review and comparing sparse versus smooth playback. The pilot can pass their exported judgments directly into the matched training test. Source footage and derived embeddings live in an external cache because redistribution terms are unresolved. The bundle includes the pilot source, pinned retrieval, blinded choices, audits, training scripts and aggregate results. [Rebuild and scoring instructions](REPRODUCE.md) · [Source license status](https://huggingface.co/datasets/InternRobotics/VLAC-Cut-Benchmark/blob/fd312e11643bfd7d747a76cad57f0330c4cc0ec0/LICENSE)
