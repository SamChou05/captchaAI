# When should an agent take its next screenshot?

**Expert timestamps have a demonstrated use. The value of extra one-tap judgments from general users remains open.** In Meituan’s playlist example, the header appears at 1.25 s and the songs appear at 1.50 s. “Which is the first view where you can choose a song?” would turn that distinction into a single selection among ordered frames. This simplification needs validation against the testers’ original annotations. [WaitLens, Fig. 5](https://arxiv.org/abs/2610.32482)

## What the lab measured

Fudan and Meituan asked two testers to independently mark the earliest moment the primary response to an action was sufficient for the next observation, with a third adjudicating. A timestamp supplies many before/after training examples. They split 102 recordings by task (7 training, 2 validation, 3 test) and fine-tuned Qwen3-VL-2B with LoRA and temporal resampling. Accuracy on 848 held-out observations rose from **54.13% to 86.08%**, versus 59.55% for Qwen3.8-Max. In independent replay of 3,868 interactions, WaitLens returned after 2.22 s on average, prematurely on 15.64%. A fixed 2 s returned prematurely on 23.60%, a fixed 3 s on 13.16%. The human-vs-automatic training-label ablation, annotation time, procurement and closed-loop impact remain open. [WaitLens, Tables I–II](https://arxiv.org/abs/2610.32482)

Tencent’s WeReplay trained on developer classifications of rendering state. Its F1 was 89.9 versus 85.5 for an off-the-shelf model, rising to 92.7 with synthetic augmentation. It replayed 23/23 new scenarios with 18.45 s mean duration versus 152.99 s for the industrial long-wait baseline at equal success. For adjacent transition tasks, Desktop-Delta reviewers approved, corrected or excluded examples, retaining 2,013 of 3,209 candidates. EvoGUI derives ordering and action targets from logs. [WeReplay](https://arxiv.org/abs/2308.06657) · [Desktop-Delta](https://arxiv.org/abs/2607.26041) · [EvoGUI](https://arxiv.org/abs/2607.17050)

## Four published Meituan failures

I extracted the eight original images from WaitLens Fig. 7 without the captions or times. On individual images, local Qwen3.5-9B called **3/4 known-premature screens ready**, including both populated screens whose service or price subsequently changed. On each pair shown in both orders it always picked the second image as later (4/8). With field-specific A/B prompts it always picked the first (4/8). An edge-density rule correctly ordered both missing-list cases and missed both updated-value cases. Exact differences covered 89–100% of pixels, with three pairs photographed by an external camera. The authors selected these cases for premature returns. The later frame’s exact readiness and fresh human performance with this evidence are unknown. [Original failures](https://arxiv.org/abs/2610.32482) · [Local judgments](industrial.json) · [Field-specific judgments](industrial_specific.json)

## A public test of perceived loading

At 30MHz, 19 employees viewed six recordings of three dashboards, each with and without browser chrome, with demos and a fixed presentation order. The prompt was “Press spacebar when website has loaded”. The first key release started the video and clock, the second stopped it. Across 114 presses, the median was **4.43 s**, with none by 2.4 s. Playback startup, interpretation and motor response all contribute. Timing of perceived completion and readiness for a particular action are different outcomes. [Study, §3.3](https://jaspervanriet.nl/assets/JSS.pdf) · [Authors’ release](https://github.com/S2-group/JSS-2022-web-performance-rep-pkg/tree/6cb96b7dc72a8791d83379c0dc3ef86f4fcbf7a6)

I selected 5.6 s as a common finished reference after inspecting the videos, before several navigate away. All human times were retained, including 15 beyond the cutoff. The 95% pixel rule finds the first frame after which every frame’s mean absolute RGB distance to the reference stays within 5% of the initial distance. The offline Qwen teacher uses the reference and binary search at 30 fps, assuming monotone readiness. After observing failures of the generic prompt I put the reference first and named the expected widgets. The revised model and pixel rule selected **identical frames on 6/6 clips**. Every press came later, median lag 1.12 s. A prefix-only condition checked every 200 ms and stopped after two consecutive positive judgments. Reported times exclude inference latency.

For each of 10,000 seeded partitions, four people supplied labels and the median of the other 15 was the target. In each transfer fold I held out both clips of one dashboard and learned a median time offset from 1 or 3 presses on each of the four training clips. Mean absolute errors weight clips equally. Repeated partitions measure variability within these 19 people and three designs.

| Predictor of held-out viewers’ median keypress | MAE |
|---|---:|
| Exact terminal pixel equality | 996 ms |
| Generic Qwen3.5-9B, prefix / offline | 2,160 / 1,721 ms |
| Revised offline Qwen or 95% pixel rule | 1,110 ms |
| Same estimate + 0.3 / 0.5 / 1.0 s | 810 / 610 / 142 ms |
| Same estimate + offset learned from 4 / 12 presses on other dashboards | 268 / 230 ms |
| Median of 1 / 3 / 4 presses on this clip | 471 / 302 / 260 ms |
| Prefix-only relative stability, 0.8 / 1.0 / 1.2 s window | 994 / 483 / 136 ms |

Four presses helped estimate a shared delay. The best fixed offset and stability window were selected in hindsight, and the latter was a post-hoc sensitivity check. Holding the estimator fixed, calibrating prefix Qwen times with four human labels gives 517 ms error versus 1,232 ms using four revised offline Qwen labels, or 399 ms with those labels plus the best fixed delay. These are retrospective predictions of human presses. Evidence for a continuing need for per-screen labels is weak.

The decisive test would compare expert timestamps, single frame selections, and automated labels from identical full recordings of plausible but stale values. Train identical prefix-only models, hold out applications, and measure premature capture at matched mean wait plus next-action success against an independent application assertion. [All measurements](measurements.json) · [Reproduction](REPRODUCE.md)
