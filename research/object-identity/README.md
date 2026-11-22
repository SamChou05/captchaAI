# When is a change in viewpoint easy for people?

A participant sees three views. Two depict the same object. They tap the different object. The renderer supplies the answer, and people contribute the accuracy and time that identify which distinctions they actually find obvious. The research question is whether a few people can identify useful evaluation examples for a contemporary vision system. The task comes from [MOCHI](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4cc613494d5a4f2feef21ecc229c06f5-Abstract-Datasets_and_Benchmarks_Track.html).

## Decision

Set aside this object-matching task as a verification candidate. On the 87 human-selected items, the designated sheet read got 83 correct. The estimated difference between historical human accuracy and this read was −1.83 percentage points, with a 95% object-pair bootstrap interval of −5.93 to +3.06 points. Three contexts each read all 87 sheet items, getting 80 right in every context and missing three in every context. The larger, single-triplet follow-up recovered **all 87 of 87** across three fresh contexts, including all three persistent misses. This comparison changes several presentation factors together. The result describes this selected set and the particular observer configuration.

| Item group | Items | DINOv2 readout | Held-out people | Designated Codex sheet read | Codex single triplet |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human-selected | 87 | 16.0% | 93.6% | 95.4% | 100% |
| Other DINO-hard | 279 | 16.6% | 77.4% | 87.5% | — |
| All DINO-hard | 366 | 16.5% | 81.2% | 89.3% | — |
| DINO-easy controls | 24 | 99.1% | 86.2% | 100% | — |

Retain the five-person calibration method for identifying low-friction items. In an exploratory sensitivity analysis we repeated the human split 100 times, reusing the same designated model responses on all 366 candidates. Average accuracy on the items each split selected was 95.5% for held-out people and 95.1% for the model. Held-out people were both correct and within three seconds 65.7% of the time on selected items versus 50.0% on matched random items. Matching preserves the object category, DINO difficulty band (at or below one sixth versus higher), and whether the designated Codex response succeeded. The gain averaged 15.7 percentage points, with a central 90% range across splits of 12.6 to 18.5 points. The splits reuse participants and items. This is a sensitivity range. The comparison measures the value of human calibration beyond the matching variables. A direct model prediction of human difficulty could be a stronger baseline.

## Protocol fixed before scoring the new responses

Use the 867 ShapeNet trials and the 186 historical participants. The 366 candidate trials scored at or below one third on the published DINOv2-Giant SVM readout. Split participant IDs into two groups of 93 using seed 2026. Within each trial select five available people from the first group. Keep trials on which at least four of those five were correct within three seconds. This gives 87 selected trials. Use all available responses from the other group to estimate human accuracy and speed, weighting trials equally. This fixed split follows an earlier exploratory analysis of the same public data across 100 splits. [Behavioral data](https://github.com/tzler/mochi_code/tree/96cd1249cee3e910f87a526a82ec7a780e8afeeb/assets)

Assign each candidate to one of three fresh Codex contexts, balanced across selected and other candidates. Add 24 positive controls on which the old readout scored at least 90%. Repeat all 87 selected trials in the other two contexts. Randomize item and option order separately in each packet using seed 341. Each packet contains 188 triplets presented on 47 sheets of four rows. Resize the original 1,000-pixel RGB squares to 256 pixels with Lanczos filtering. Use a four-pixel gray gutter. Assignments and option order are fixed before collecting model responses. [Image release](https://huggingface.co/datasets/tzler/MOCHI/tree/6b3b2c3f46ba2c7936273bb521108e51be52fb67)

In each context the observer receives only images and the task instruction. It can use the image viewer to inspect sheets and write one forced choice per row. The prompt excludes metadata, answer keys, image-processing tools, browsing and outside help. The three observers use the same default Codex model configuration in separate contexts. An exact checkpoint identifier is unavailable. The paper’s participants had five practice trials, trial feedback, a keyboard response and a roughly ten-second limit. The model sees a different layout, with no time limit or correctness feedback. These are different viewing conditions. [Original protocol](https://arxiv.org/html/2409.05862#A1)

## Outcomes

1. Compare the designated primary model response with held-out human accuracy on the 87 selected trials, all 366 candidates and the 24 easy controls. Report the share of human responses both correct and within three seconds.
2. On the 87 selected trials, measure how often all three model reads fail. Among primary misses, measure success of the other two reads. This tests whether a first miss is stable to a new context and a shuffled layout.
3. Treat a repeated miss as a candidate for a larger, single-triplet follow-up. Report uncertainty resampling whole object pairs because the same two objects can appear with their roles reversed. The intervals condition on the participant split, selection rule and recorded model reads.

Before inspecting correctness, we extended the larger-image follow-up to all 87 selected items. Each of three additional fresh contexts sees 29 items, one triplet at a time. Use seed 719 to reassign and reshuffle. Place two 512-pixel tiles side by side and center the third below on a white 1,024-pixel square. The observer answers before requesting the next triplet. This changes resolution, layout and batch size together. Compare paired outcomes with the designated sheet response and check recovery on items all three sheet contexts missed.

Website security, generalization to new shapes, and first-time phone performance require separate studies.

## Reproduce

From this directory, run `python3 analyze.py` with NumPy installed. The script fetches two small CSVs from the pinned MOCHI commit. For offline scoring, supply `--source-dir` pointing to a directory containing `benchmark.csv` and `df_behavior_subjects.csv` from that commit. Tested with NumPy 2.3.5. Human and older readout scores are converted from chance-normalized units to raw accuracy. The script verifies the human conversion against the individual responses.

`responses.csv` contains all 651 recorded judgments. The key is the phase, observer, page and row. `order` lists the three zero-based source indices in display order. Preserve leading zeros. `choice` is the one-based display position. `primary` marks the designated response for each item within a phase. Each observer index denotes a separate context within its phase. Replaying the analysis scores these saved judgments. A new model run can produce different choices.

To regenerate the displayed images, download the [pinned image parquet](https://huggingface.co/datasets/tzler/MOCHI/resolve/6b3b2c3f46ba2c7936273bb521108e51be52fb67/data/train-00000-of-00001.parquet) and run `python3 rebuild.py /path/to/file.parquet /path/to/output` with Polars and Pillow installed. All 228 PNGs regenerated byte-for-byte using Polars 1.44.1 and Pillow 12.3.0. We verified the 651 archived judgments against the original answer files and independently checked the 87 individual-trial answers against the image release’s key. The benchmark is public, so prior exposure in model training is possible.
