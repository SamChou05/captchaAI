# Will a realism vote pick the clip that shows what actually happened?

**I would drop “Which video is more realistic?” as a verification question.** People chose the filmed continuation over a generated version 63.1% of the time across 59 scenes. A simple classifier trained on other scenes identified the recording on 220 of 236 sampled pairs. On those same pairs, the average human vote scored 62.9%. A second experiment found that a realism vote gives a small amount of information about how another viewer will vote. Asking that broad question gives a weak signal about a specific physical event, such as whether a row of dominoes falls.

## What people actually did

Rapidata showed two approximately five-second continuations of the same filmed setup, side by side, and asked “Which video is more realistic?” In a second condition the filmed continuation appeared above the candidates. Their benchmark uses the decisions to compare video generators. It includes the real recording as a hidden competitor. This lets us measure the consequences of using that recording as a verification key. The original question asks about perceived realism. A generated scene can legitimately look more realistic to someone. The unit is an archived vote, with participant identity, prior practice, response time and skips unavailable. All analyses use raw vote counts. We selected 59 ordinary scenes from 65 using a prompt-text filter before inspecting votes. [Original data and interface](https://huggingface.co/datasets/Rapidata/image-to-video-physics-human-feedback-benchmark/tree/d2be9313e672b83e37bcf73c76f23510cce0b879) · [DeepMind recordings and benchmark](https://github.com/google-deepmind/physics-IQ-benchmark)

## Can the filmed clip serve as an answer key?

On 2,595 blind comparisons, **9,048 of 14,503 votes** picked the actual recording. The mean with equal weight per scene and then per pair is **63.1% (95% interval 60.6–65.6%)**. We replayed screening a pair by first asking four voters and requiring unanimity for the recording. On average **22.2%** of the original distribution survives. A held-out vote then chooses the recording **76.9%** of the time (73.8–79.7%). We average exactly over all held-out vote assignments within each pair. On the 1,043 pairs measured both ways, showing the reference raised selection of the recording by **20.4 percentage points** (17.8–22.8). In this condition the reference itself is one of the two candidates. [Screening estimates](screening.json)

| Comparator on the same 236 pairs | Chooses recording |
|---|---:|
| Archived blind vote, equal scenes and pairs | 62.9% |
| First-frame statistics only, trained on other prompts | 84.7% |
| Statistics from nine frames, trained on other prompts | 93.2% |
| Nine frames, excluding the candidate generator from training as well | 91.5% |

The classifier sees color, detail and temporal variation from resized pixels. Training uses known recording provenance. The train and test prompts are disjoint, including repeated prompt strings across scene variants. Capture and encoding differences can produce these signals. On a subset of 59 direct comparisons, a blinded Codex reader trying to judge realism chose the recording **33/59** times. People averaged **61.0%** and the pixel classifier chose the recording **56/59** times. The difference between the two automated results shows why a generalist-only comparison is a weak test of this proposed key. Codex saw nine evenly spaced stills per clip and the original voters saw moving clips. [Same-item results](provenance.json)

## Does the tap recover a physical event?

We inspected only the recordings, defined [37 specific visual questions](events.tsv), then froze them before scoring the generated clips. Examples include “Does red liquid spill onto the tray?” and “Do the dominoes on the far left side of the duck fall?” Two separate blinded Codex readers coded each clip from nine frames, with an unsure option. We require agreement of both readers on both candidates and exactly one candidate matching the filmed event. The source human voters rated overall realism. The event answers for generated clips come from **model readers**. Human accuracy at directly answering the specific question remains open.

The first sample contains 74 actual cross-generator comparisons in the 37 event scenes. The readers agreed on 177/185 clips including recordings. They both recovered the declared event on 36/37 recordings. Nineteen pairs met our criterion. Before inspecting the realism votes we selected a second cohort of 185 new generated clips in the same scenes, choosing sets with many direct comparisons in both conditions. Readers agreed on 178/185. Of 264 comparisons, 104 had both candidates matching the filmed event, 49 had both differing, 21 had an ambiguous code and **90 pairs across 27 scenes had exactly one match**. The cohorts share scenarios and their recordings. We exclude ties on the event to measure choices where the tap changes the outcome.

| Selector | Initial 19 pairs | New 90 pairs |
|---|---:|---:|
| One archived blind realism vote | 65.3% | 50.2% |
| One archived realism vote with filmed reference | 71.3% | 62.0% |
| Automated final-frame similarity in regions that moved | 80.0% | 66.9% |
| Qwen3.5-9B asked the explicit question, with the recorded answer supplied to the selector | 93.3% | 90.6% |

These results weight scenes equally. Showing the recording improves the human choice by **11.9 points** (3.5–20.2) in the second cohort. A blinded Codex realism rating reaches 61.2%, or 67.8% with the recording. When Qwen also has to read the answer from the recording, it scores **86.9%**. Qwen sees 17 sampled frames as a low-resolution video. The clear-event selection and common question make the event-conditioned models well suited to this derived target. These numbers compare two different questions against a limited criterion. They measure whether a realistic-looking output reproduces one particular observable result. [Initial results](events.json) · [New clips](extended/events.json)

## Can a tap predict another viewer’s choice?

Across the full 264 new comparisons, we predicted a separate blind vote using pixel similarity, event-specific Qwen scores, Codex realism scores with and without the reference, and generator identities. We trained a fixed ridge model on other prompts. Adding one archived blind vote about the **target pair** changed agreement from **62.5% to 63.3%** (+0.79 points, interval −0.68 to +2.44). Three votes raised it to **64.8%** (+2.26 points, +0.31 to +4.42). One vote reduced mean squared probability error by **0.0025** (0.0008–0.0042). We integrate over every possible draw of input votes and withhold those votes from the target. These are predictions of preferences on the same candidate pair. Respondent IDs are absent, and the resulting model family is calibrated on historical votes. [Initial incremental results](reusing.json)

We then added four automatic signals from a physics specialist and motion analysis. These include V-JEPA2-H prediction surprise, two latent comparisons to the recording and a motion-mask overlap measure. On predicting the next blind vote, one blind vote added **0.68 points** (−0.51 to +1.98) over the expanded model's 61.66% agreement. Three added **1.40 points** (−0.62 to +3.79). The one-vote reduction in mean squared probability error persisted at **0.0024** (0.0009–0.0041). On predicting another vote with the reference shown, a reference-informed tap added 2.92 points (+0.81 to +5.35) over 63.88%. On the 90 decisive **events**, adding one blind vote changed the expanded model's 87.53% accuracy by **exactly zero**. The strong evidence here concerns estimating the distribution of viewer preferences. [Expanded results](specialist.json) · [Feature computation and limits](latent/README.md)

## Reproduce

From this directory with Python 3.10+, NumPy and scikit-learn, run the following. The compressed catalog and vote counts live in the parent directory. Descriptors, original pair IDs, labels and blinded responses are included locally. Confidence intervals use 4,000 paired resamples clustered by prompt, conditional on the selected items and fitted models.

```sh
python3 screen.py
python3 provenance.py
python3 compare.py .
python3 compare.py extended
python3 reuse.py
python3 reuse.py latent/scores.json
```

We reproduced all five numerical reports from the archive. Both sampling procedures reproduce exactly. We confirmed the SHA-256 of all 480 downloaded clips and checked the vote-withholding calculation against exhaustive enumeration. For raw reconstruction, `select_cases.py` generates `wanted.json` from direct comparison triangles. Each scene has two generated pairs with distinct candidates, each directly compared to the recording in the blind condition and to each other in both conditions. `extend.py` selects five new clips per event scene by graph connectivity alone. The adjacent study's `videos.py` retrieves the requested clips. With PyAV and Pillow, run `packets.py`, `features.py` and `reduce.py` in the primary directory, then the corresponding scripts from `extended/` with `--extended` on `packets.py`. The source model script `native.py MODEL_PATH` uses MLX-VLM 0.7.12 and cached Qwen3.5-9B. It resumes from saved responses. The archived subjective model readings are the exact judgments used in the comparisons. Raw videos have separate source terms. [Source protocol and licenses](https://huggingface.co/datasets/Rapidata/image-to-video-physics-human-feedback-benchmark)
