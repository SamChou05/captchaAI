# Would a few people change the camera clip a lab selects?

Three human votes helped when the lab knew the two generator names and the requested movement. They raised agreement with a separate voter from **67.14% to 70.12%**. A prior that also measured the movement in the videos already reached **71.16%**. With three additional votes it reached **71.11%**. The votes changed 3.87% of selections, with improvements and regressions nearly cancelling. The next question requires first-time viewers to identify the movement of a single short clip. [Aggregate results](results.json)

## What people actually judged

Rapidata showed a reference animation of the intended movement and two roughly five-second videos generated for the same starting image and instruction. Qualified raters selected the closer match. We used 11,450 individual choices across 1,812 pairs, 945 unique videos, 22 starting scenes, eight single commands and six models with explicit camera conditioning. The models are Yume 1.5, Sana WM, Alaya World, Atlas, Cosmos 3 Nano and Dream X World. Rapidata translated the camera path into keyboard and mouse input for Yume. Our action labels describe what was requested. The votes measure reference-based preference. [Protocol](https://www.benchmark.ai/camera-movement/methodology) · [Pinned release](https://huggingface.co/datasets/Rapidata/image-to-video-camera-movement-human-feedback-benchmark/tree/b66c95ebba65f1ac0f12b3e071d74184b7283eed)

The source reports distinct annotators per matchup. Its public records lack stable rater IDs, preventing an independent check of identity across batches. Most pairs have five votes (1,394), followed by 364 with ten, 48 with fifteen and six with twenty. There are 33 exact ties, including a 5–5 split for a forward move in the living room by Dream X World and Yume. We retained ties and used unweighted choices.

## Buying votes on the pair under review

Each row predicts one held-out vote on an unseen scene. We evaluated all possible ways of drawing the panel and then a different vote from that pair. Agreement means the fraction of held-out choices matched by the selected clip. Each pair has equal weight. Brier score measures squared probability error, where smaller is better. Intervals resample whole scenes and condition on fitted predictions.

| Additional votes | Pairs | Prior → updated agreement | Change in percentage points, 95% interval | Prior → updated Brier | Changed selections |
|---|---:|---:|---:|---:|---:|
| 1 | 1,812 | 71.16% → 71.01% | −0.15 [−0.34, +0.05] | .18968 → .18941 | 2.78% |
| 3 | 1,812 | 71.16% → 71.11% | −0.05 [−0.40, +0.28] | .18968 → .18891 | 3.87% |
| 5 | 418 | 69.14% → 69.83% | +0.69 [+0.05, +1.38] | .19683 → .19480 | 6.38% |
| 5 from earliest batch, predict a later batch | 414 | 68.69% → 69.17% | +0.48 [−0.33, +1.40] | .19879 → .19644 | 6.52% |

Five votes require at least six available responses. This restricts the comparison to re-rated pairs, which may differ systematically. Among 435 close calls (prior between 40% and 60%), three votes changed 16.1% of choices and agreement went from 54.37% to 54.17%. In the 108 close calls with later batches, five early votes raised agreement from 53.86% to 55.34%, a gain of 1.48 points [−1.65, +5.00]. Defining closeness from generator and command alone gave essentially zero three-vote gain across 539 pairs. Three judgments on all 1,812 pairs cost 5,436 responses. Rapidata advertises a starting rate of $4 per thousand, equivalent to $21.74 at that rate. The actual price for this qualified video audience and response latencies are undisclosed. The experiment reused existing votes. [Provider pricing](https://www.rapidata.ai/pricing)

## Reusing votes on new scenes

We sampled a single vote on each of 64 or 256 distinct pairs from other scenes, then ranked the two offered generators on the held-out scenes. Each sparse result averages 100 draws. A rule that selects the clip with greater optical flow along the requested direction reached 67.83% without human labels. It was the strongest of five automatic rules in hindsight.

| Training votes from other scenes | Global generator ranking | Generator × command | Generator × command with flow |
|---|---:|---:|---:|
| 64 | 58.97% | 59.89% | 65.58% |
| 256 | 61.36% | 63.29% | 67.63% |
| All other-scene votes | 62.27% | 67.14% | 70.79% |

At 256 votes the flow ranker differed from the automatic rule by −0.21 points [−1.59, +1.16]. Using all other-scene votes yielded +2.96 points [+1.48, +4.45]. These are comparisons between two candidate outputs. For routing among **all six generators before generation**, the full-data global ranking always nominated Yume. Command-specific routing switched to Atlas on 55 of 158 requests, including all turns and downward tilts. Only 29 switches had direct head-to-head ratings on the held-out scene. Atlas drew 60% of votes averaged over those 29 pairs. Accounting for missing comparisons and counting identical nominations as ties bounds the overall share for command-specific routing between 43.6% and 60.1%. The sparse routers achieved 50.1% and 50.3% on observable comparisons at 64 and 256 votes.

## Blind recovery and the pilot clips

ACaM asked trained graduate annotators to identify movement from four options on curated four-second Veo outputs. Reported accuracy was 98.05% for people, 73.01% for Gemini 3.1 Pro and 78.20% for the authors’ specialized Qwen3-VL-8B. Humans screened, relabeled or rejected clips during construction. The proprietary models received one frame per second. The public items supply a final class and choices, with individual responses and the original requested class for relabeled failures absent. We found no joined record of a joystick command, an uncurated output and individual blind perceived-action reports. First-use accuracy on two-second clips remains unmeasured. [ACaM paper, sections 3.3 and 12](https://arxiv.org/html/2607.03043v1) · [ACaM data](https://huggingface.co/datasets/Yuwen2024/ACaM-Bench)

The external `manifest.json` contains 208 authentic generated clips, one per model (Yume and Sana), command and complete scene (13). Selection used coverage only. Each scene has a left and right translation, left and right turn, forward and backward translation, and upward and downward tilt. Left turns were commanded at 90°, right turns at 45°, and tilts at 30°. Each original has 81 frames at 16 fps and 1310×720 resolution. We kept the first 32 frames at original speed, fit them within 384×216 with aspect-preserving padding, and encoded silent H.264. All 6,656 frames decoded, with 32 distinct frames per clip. The direct Yume–Sana comparisons cover 57 pairs and 365 votes on the full-length originals. Keep the manifest's action field hidden from readers. Independent participants would report what they perceive, including “unsure,” and separate judges would rank matched outputs. Full-clip rankings alone cannot validate the shortened task.

## Reproduce

Use Python 3.12, the dependencies in `requirements.txt`, and FFmpeg/ffprobe (tested with 4.4.8). From this folder, run into an external work directory. Downloads total about 1.2 GiB. The script verifies the 165 metadata shards against their pinned hashes and checks a combined digest of 948 original clips (945 for ranking and three additional clips for the balanced pilot). It saves media, source URLs, hashes, prompts, per-pair votes, fold assignments and intermediate predictions in the work directory. Rapidata releases annotations, instructions and reference animations under CC BY 4.0. The input stills are under their Pexels or Pixabay terms. Generated outputs follow each provider’s terms. Only scripts and aggregate measurements are archived here. [Dataset terms](https://huggingface.co/datasets/Rapidata/image-to-video-camera-movement-human-feedback-benchmark/blob/b66c95ebba65f1ac0f12b3e071d74184b7283eed/README.md#licensing--attribution)

```sh
uv venv --python 3.12 /tmp/rapidata-env
uv pip install --python /tmp/rapidata-env/bin/python -r requirements.txt
PATH="/tmp/rapidata-env/bin:$PATH" bash run.sh /tmp/rapidata-replay
diff -u results.json /tmp/rapidata-replay/results.json
```

The five outer folds group by source still (seed 91820). All pairings, generators and commands from a scene stay together. Within each training fold, held-out scenes supply predictions for fitting a convex blend of Bradley–Terry variants and a boosted regressor. Candidate features are model identity, model × command, matchup × command and full-clip Farnebäck flow at 4 fps and 144×80. An interpolation weight between the prior and the panel fraction minimizes inner held-scene Brier score. Panel sampling uses exact hypergeometric probabilities without replacement. Timestamp blocks support a separate chronological comparison. Intervals use 5,000 paired cluster resamples of the 22 scenes (seed 7334). The analysis is exploratory. We inspected coverage and aggregate counts before choosing the design, then added the automatic-rule and metadata sensitivity comparisons after seeing the primary results.
