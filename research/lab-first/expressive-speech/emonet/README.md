# “How clearly did that voice sound amused?”

The shortest authentic task we found uses three choices. A listener hears one synthesized acting clip and selects **absent, mild or strong** for a named expression. EmoNet‑Voice used this question to evaluate perceptual models. Among 448 complete recordings lasting at most three seconds, a single expert grade per training clip yielded little help for choosing examples on other recordings. A tempting 91.9% human verification score came from clips selected for additional ratings. Accounting for that selection changed the interpretation. [Original expert protocol](https://arxiv.org/abs/2506.09827) · [Public data](https://huggingface.co/datasets/t1a5anu-anon/emonet-voice-bench)

## Where the clips and labels come from

The creators directed GPT‑4 OmniAudio to act out particular expressions in 11 voices and four languages. Their benchmark contains 12,600 rows. Six psychology experts heard the named target and graded the delivery 0 for absent, 1 for mildly present, and 2 for intensely present. The authors report 33,605 grades and a mean duration of 10.36 seconds. They requested a third rating after two positive grades, plus some additional ratings on a random subset. The expert labels evaluate a recognition model whose large-scale training uses model-generated labels. The benchmark’s three-point action matches the proposed judgment. Application to first-time website visitors requires a separate measurement. [Paper, §3.3](https://arxiv.org/html/2506.09827v2)

We selected 30 ordinary acting directions by label name before evaluating the scores. Among eligible nonduplicate clip×direction records, **45 last ≤1 s, 225 last ≤2 s and 448 last ≤3 s**. These are whole rated media files, including very short segments of longer synthetic performances. The 448 records have 445 source filename stems, and no two share both stem and direction. We used 430 clips with at least one grade from each of two disjoint panels of three experts. The split maximizes coverage using assignment patterns alone. For curation, the compared clips share a style and can contain different words. The E‑VOC study covers exact wording. [Cohort](prepare.py) · [E‑VOC study](../README.md)

## Can a lab curate better synthetic examples?

For each of three grouped folds, train on 128 clips outside the fold, drawing one recorded expert grade per clip. For every pair of held-out clips with the same named style, choose the stronger and measure its mean rating by the **other three experts**. Give equal weight to each acting direction. Input features are VoiceCLAP’s acoustic representation, the published VoiceCLAP target-specific score, Gemma 4 12B and Qwen3‑Omni grade probabilities, duration and the target style. The learner also has a specialist calibrated with the donor panel’s ratings of longer clips, excluding stems in the short cohort. The three-score ensemble averages that specialist’s output with Gemma and Qwen. We checked the local VoiceCLAP extraction against the published item scores, Pearson r = .9999 across the 448 clips. Its upstream training lineage includes synthetic speech from the parent corpus, so it is a deliberately strong existing comparator. [Published specialist scores and lineage](https://huggingface.co/laion/voiceclap-commercial-attribute-heads) · [Results](results.json)

| Selector | Mean held-out grade, 0–2 |
|---|---:|
| Random | .599 |
| Longer of two recordings | .710 |
| Direct VoiceCLAP | .795 |
| Direct Qwen3‑Omni | .796 |
| Direct ensemble | .812 |
| Train on 128 matched automated scores | .812 |
| Train on 128 individual expert grades | .772 |
| Train on 128 presence bits derived from those grades | .770 |
| Train on 128 strong-expression bits | .751 |

Across 888 comparisons within 30 styles, the difference between training on expert grades and matched automated scores was **−.040 [−.082, +.0004]**. Reversing the expert panels gave **−.008 [−.033, +.017]**. Restricting to ≤2 s yielded **−.019 [−.073, +.033]** on 205 comparisons. Adding an expert grade for *both current candidates*, using a fixed 25% blend with the full historical scorer, changed .762 to .742, difference −.020 [−.057, +.013]. Reviewing just one randomly chosen candidate gave −.002 [−.029, +.029]. No same-text output choice or policy update is implied by this curation test. [Results](results.json)

## Why the apparent human advantage is unreliable

With two agreeing broad presence grades from the donor panel, a held-out expert agreed **91.9%** on a **17.2%** subset of 430 clips. A learned model agreed 77.0%. Getting two donor grades *and* a test grade depends on the original assignment. The authors’ extra-rater rule introduces substantial selection. Of 189 short clips with exactly two grades, **166 have differing presence judgments**. Of 259 with at least three grades, **162 are unanimous**. The public rating lists are sorted by expert number in all 12,600 records, so the list order carries no identifiable chronology. [Observed panel comparison](results.json) · [Order-free analysis](bounds.json)

The original pair’s agreement is bounded even when we allow any recorded pair on every clip to have been first. On a two-rater item, the original pair is fixed. On a three- or four-rater item, a unanimous grade forces agreement and a mixed set has possible disagreement. For broad presence on all 448, the minimum possible count of agreements is **23 + 162 = 185 (41.3%)**. At most **23 + 259 = 282 (62.9%)** can agree. These are finite-sample identification bounds. They allow more assignments than the true protocol, so the upper bound is deliberately generous to the human performance estimate.

| Task using a single reference | Maximum human advantage over the named model, any initial pair |
|---|---:|
| ≤2 s, absent / mild / strong, raw Gemma | −4.22 points |
| ≤2 s, absent / present, raw Gemma | −3.33 points |
| ≤3 s, absent / present, model trained on other clips | −4.46 points |

For this table **either member of the initial pair is equally likely to be the reference**. For every clip we take the greatest possible difference between the second expert’s match rate and the model’s match against the same key, then average. A fixed historical first rater as key gives wider bounds. On ≤3 s, a constant “present” matches 47.1% under uniform random order and 41.4–52.3% across possible pair assignments. On a positive-only key set, that constant answer passes by construction. For **two agreeing references followed by a third**, all allowed orders and unobserved third ratings imply a human-minus-learned-model range **−23.6 to +15.0 points**. The data leave that advantage unresolved. [All bounds and constant controls](bounds.json)

## Can an accepted tap still add information?

Consider a reference judge who heard the style and a visitor who also reports it present. Both “mild” and “strong” pass a broad check, allowing the degree to supply information. Among 119 clips with an observed triple allowing such a pass, the exact grade differs between the visitor and key in **37.3%** of eligible role assignments. We asked whether that extra grade improves a forecast for a third expert, giving the model the original key’s **full** grade and the successful broad check. We used the published specialist, Gemma, Qwen, style and duration, and removed the outcome expert from every training role. Training used longer performances with disjoint stems and other short recordings. An observed tuple of roles is weighted by its probability under uniform ordering, then conditioned on a positive pass. Unobserved outcomes from clips without a third rater remain outside this test.

| Outcome on the third judge, grades rescaled to 0–1 | MSE improvement from the accepted grade, 95% interval |
|---|---|
| All 119 eligible clips | −.0010 [−.0083, +.0040] |
| 40 eligible clips ≤2 s | +.0010 [−.0074, +.0073] |
| 31 eligible clips where the calibrated machine missed the positive key | −.0002 [−.0108, +.0103] |

Across all 119, the baseline MSE was .1699 and adding the grade gave .1708. Unknown role order permits gains from −.0269 to +.0271 on the observed triples, conditional on the fitted forecasts. The data provide room for disagreement about strength, with little evidence that collecting it improves a prediction after a broad match. On all 448 clips, taking a single extra grade before any key agreement gave a change of −.0056 [−.0157, +.0020] in forecasting another grade. [Residual analysis](residual.json)

The six experts and adaptive request for additional ratings limit generalization. The 2,000 resamples reweight test styles and expert identities, conditional on sampled clips, ratings and fixed fits. These intervals address sampling variation separately from the order-free bounds. They leave average webpage response time, skips and reaction to a fresh one-tap interface open. [Protocol](PLAN.md) · [Reproduction](../REPRODUCE.md)
