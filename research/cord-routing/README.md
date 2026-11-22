# Can one waypoint improve a HANDLOOM cable trace?

A robotics perception team needs to follow a particular cord through loops and crossings. A possible annotation task shows a photo with two marked ends of a section and asks someone to tap the cord roughly halfway along it. Would that tap help the team recover the rest of the section? **A point from a reference trace improved route selection, and a blinded Codex observer supplied almost the entire improvement.** We also tested a short directed stroke as a richer cue. The study uses real cable photos and the published HANDLOOM model. The cues from the reference are retrospective samples of longer annotations. The time and accuracy of a person asked to make a single tap or stroke remain unmeasured. [HANDLOOM paper](https://proceedings.mlr.press/v229/viswanath23a.html) · [Pinned code and data](https://github.com/vainaviv/handloom/tree/4b23ef54ccb85d814965f8ae1c22e91f3e5171ed)

## Task and data

The HANDLOOM team used hand-labeled real paths alongside synthetic training data. In a separate multi-cable inspection experiment they reported 80% success identifying the corresponding adapter from a cable endpoint, using a majority of three images. Here the task is local centerline estimation on one still image. A useful waypoint distinguishes a skipped loop or a mistaken branch when several predicted routes have the right endpoints. The recorded path can supervise a tracer or serve as an evaluation reference. [Paper, sections 4.1 and 5.2](https://proceedings.mlr.press/v229/viswanath23a/viswanath23a.pdf)

**Split audit.** The 110 released real test records cover 87 photos. Comparing Git blob hashes reveals 75 annotation files, spanning 58 photos, identical to files in the training directory. The remaining 35 annotated spans in 29 photos are the evaluation set. The median span is 593 native pixels long (range 383–2,493). Its ends can be inside a longer cord. We use the 75 overlapping records as training data only in the [separate route selection study](selector.md). Their photos are disjoint from the 29 evaluation photos. The original training code monitors test loss to save checkpoints, so this split establishes exact training-image separation only. Capture-session independence and prior use in checkpoint selection are unresolved. [Data](https://github.com/vainaviv/handloom/tree/4b23ef54ccb85d814965f8ae1c22e91f3e5171ed/data/real_data) · [Training code](https://github.com/vainaviv/handloom/blob/4b23ef54ccb85d814965f8ae1c22e91f3e5171ed/model_training/train.py#L82)

**Inputs.** Both model and specialist receive a 1032×772 photo and 24 px of correct path at either end. The endpoint stubs disambiguate which direction to follow. The Codex observer sees cyan and orange stubs, a coordinate ruler, and the instruction to report the x,y position halfway along the cord. It provides one answer per item in a fresh context, with no outcome feedback. No latency was recorded. The reference click is the exact arc-length midpoint computed from the hand-annotated path. The reference stroke contains three points spanning 24 px, centered at that midpoint. Neither is a fresh response to the short task.

## Results

The primary score measures the fraction of positions in the **unhinted portions of the path** where the predicted point lies within 12 px of the reference at the same relative arc length. It measures progress in order and is sensitive to length errors. Coverage measures how many of the same reference points fall within 8 px of any part of the proposed path. We average spans within each photo, then give the 29 photos equal weight. The values are point-level metrics, so a score of 75% means three quarters of evaluated points met the threshold.

| Method | Ordered within 12 px | Coverage within 8 px | Mean ordered error |
|---|---:|---:|---:|
| HANDLOOM traces from both ends, joined by seam quality | 57.02% | 90.58% | 22.18 px |
| Select using the straight-line midpoint between ends | 37.99% | 81.01% | 36.72 px |
| Select using the Codex point | 63.73% | 94.26% | 15.59 px |
| Select using the exact reference midpoint | 65.45% | 94.24% | 15.22 px |
| Select using a noisy reference point | 67.45% | 93.82% | 15.31 px |
| Restart using the specialist’s own predicted midpoint and tangent | 64.32% | 90.45% | 21.01 px |
| Restart using exact midpoint and inferred tangent | 61.54% | 94.15% | 15.74 px |
| Restart using Codex point and inferred tangent | 72.94% | 94.76% | 13.27 px |
| Restart using a reference-derived directed stroke | 74.54% | 97.16% | 10.14 px |

**Point selection.** The Codex click was within 12 px of the reference’s central 35–65% band on **35/35** spans, and a median **2.92 px** from the exact midpoint. The specialist’s own midpoint met the band criterion on 30/35. Reranking with the exact reference midpoint gained **8.43 percentage points** over seam quality alone (95% paired photo bootstrap 1.60 to 17.12). Against Codex, the gain was **1.72 points** (0.00 to 5.17), from one improved span and 34 ties on the ordered score. A reference tap at 40% or 60% of the path led to 69.13% or 66.76% ordered recovery. The noisy condition averages over 100 draws per span within the central band plus independent 6 px standard deviation on each coordinate. These sensitivity checks show how precise point placement affects the selection rule.

**Stroke and extra computation.** Restarting from the reference stroke improved the ordered score by **10.22 points** over restarting from the specialist's own stroke (−1.81 to 22.44). The gain over restarting with the Codex point and inferred direction was **1.60 points** (−9.90 to 11.44). For coverage the corresponding gains were **6.71 points** (2.29 to 12.01) and **2.40 points** (−0.55 to 6.41). Even the exact click performed worse than the Codex click when used to estimate the tangent. The estimate depends on which nearby segment the reconstruction uses. A small coordinate change can alter the restart and the resulting loop. The fixed model run and small set of photos leave substantial uncertainty about other scenes. Direct human short-stroke performance and a human advantage over an automatic cue remain open questions.

## Reconstruction

The specialist uses the released ResNet-34 U-Net checkpoint, original crop preprocessing and autoregressive tracing, with CPU inference in evaluation mode. The pipeline predicts inward from both endpoints using three starter points 12 px apart, for up to 160 additional steps. For this two-endpoint task we added a splice procedure. It samples the two traces every 6 px and proposes joins where 24 px windows agree in position and direction. The prior cost is RMS disagreement plus 0.5 px per 100 px of path, discouraging extra loops. A click reranks those same proposals by adding the distance to the candidate’s central band beyond a 12 px tolerance. A stroke starts two additional traces from the middle, one in each direction, joined to the corresponding endpoint traces. To infer a tangent from a click, take the nearest point on the selected route’s central band and sample its neighbors 12 px either side. Candidate generation in the point comparison uses only endpoint stubs and the image. [Original tracer](https://github.com/vainaviv/handloom/blob/4b23ef54ccb85d814965f8ae1c22e91f3e5171ed/handloom_pipeline/tracer.py) · [Our route construction](route.py)

Scoring samples 41 points on each of the 10–30% and 70–90% arc-length intervals, excluding the supplied endpoint and midpoint stubs. The 12 px threshold matches one tracer step. The secondary coverage threshold of 8 px is a separate geometric check. Intervals use 5,000 paired resamples of whole photos, seed 70391. They condition on this fixed model run, scoring rules and annotated spans. The idealized reference cue and the held-out portions come from the same archived annotation. The inspected application’s endpoint-identification rate measures a different outcome.

## Reproduction

From this directory, run `python3 analyze.py` with NumPy and SciPy, adding `--json` for the full estimates. The compressed [trace archive](traces.jsonl.gz) includes one JSON line per source record, with its photo hash, overlap flag, ordered reference and model trajectories. Each of 110 records has forward and backward traces. Each of the 35 held-out spans also has forward and backward restarts for four stroke conditions. The [waypoint file](waypoints.csv) preserves the 35 recorded Codex answers and their source record IDs. The photos and model weights stay in the upstream release.

To regenerate, the following commands download about 362 MB into a separate directory, verify the source hashes, and check every trajectory. `source.py` uses the public GitHub tree at the pinned revision. The full CPU run uses the study’s 2023 architecture with current compatible dependencies. The original run used Python 3.12.16 on macOS. An offline score needs only the first line of packages below. The optional packet command recreates the images with shuffled IDs K001–K035, seed 651398, and the original instructions.

```sh
python3 -m venv /tmp/handloom-venv
source /tmp/handloom-venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.17.1
python -m pip install torch==2.15.0 torchvision==0.29.2 segmentation-models-pytorch==0.3.1 imgaug==0.4.0 opencv-python==4.11.0.86 matplotlib Pillow
python source.py /tmp/handloom-source
python infer.py /tmp/handloom-source
python packet.py /tmp/handloom-source /tmp/waypoint-packet
python analyze.py
```

`infer.py` checks all 500 trajectories and all 110 reference records against the archive. Its optional `--write` regenerates the archive. `common.get(i)` returns the reference chain and loads the original photo if `HANDLOOM_SOURCE` names the prepared source folder. The [candidate bank](bank.py) derives up to four diverse routes per span from the specialist trajectories for the separate selector experiment. It excludes interior reference points during proposal generation.
