# How much of a rental application does a two-field worker need to see?

With a 30-source-word allowance, the selector showed evidence for both assigned answers in **159 of 207 public field pairs (76.8%)**. Showing the full application yielded 188 pairs with detectable evidence, so the brief retained 84.6% of those pairs. On a separately reported cohort of 24 fictional applicants written in four different layouts, the same selector retained evidence in **115 of 216 pairs (53.2%)**, or 68.5% of the 168 pairs detected in the full text.

Each applicant contributed nine two-field assignments and one separate, single-field comments assignment. The selector learned where to look from 23 original training applicants. It had only the applicant narrative and assigned field labels when choosing excerpts from each held-out document. The scorer then checked whether each complete value and the cues needed to identify its role occurred within an excerpt. The assigned-fields model experiment used the full narrative. These shorter briefs were evaluated offline.

## Both answers visible

Counts include every two-field job in its cohort. The lead baseline shows the start of the document. The hindsight ceiling can use the reference values to choose the best two excerpts of any lengths within the same combined allowance. The full-text score was 188/207 on the public cohort and 168/216 on the fictional cohort at every setting.

| Source-word allowance | Public lead | Public selector | Public hindsight | Fictional lead | Fictional selector | Fictional hindsight |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 6 | 107 | 181 | 0 | 78 | 168 |
| 20 | 26 | 149 | 188 | 24 | 101 | 168 |
| 30 | 50 | 159 | 188 | 54 | 115 | 168 |
| 50 | 93 | 174 | 188 | 72 | 128 | 168 |

At 30 words, the selector gained 52.7 percentage points over the lead baseline on the public cohort (paired applicant bootstrap 95% interval 47.3–57.5), and trailed hindsight by 14.0 points (10.1–18.4). The corresponding fictional-cohort differences were +28.2 points (24.1–32.4) and a 24.5-point shortfall (19.0–30.1). Repeated jobs from each applicant stayed together during resampling. The final comments singleton retained evidence in 16/23 public jobs and 15/24 fictional jobs. Full-text singleton coverage was 18/23 and 24/24.

## Reading burden and field dependence

Across all ten assignments per applicant, public briefs contained a median of 21 source words because excerpts for adjacent facts often overlapped. Including the field labels and visible menu options brought the median to **29 words**, the 90th percentile to 35 and the maximum to 42. The corresponding median with the full narrative was 137. Fictional briefs had a median of 24.5 source words and 31.5 words with labels and options (90th percentile 36, maximum 42), compared with 105 for the full narrative. These measurements cover words presented. Visitor reading time, answer accuracy, editing time and abandonment were unmeasured.

The 30-word selector preserved name and email together on all 23 public applicants and 23/24 fictional applicants. Street address and city survived together on all 47. On the public applicants, move-in date and lease term fell from 23/23 with the full narrative to 11/23 in the brief. Income and employment tenure fell from 13/23 to 9/23. On the fictional applicants, income and tenure fell from 6/24 to 0/24, and maximum rent and preferred area fell from 12/24 to 0/24. Across the four fictional prose layouts, 30-word selector coverage ranged from 26 to 32 of 54 pairs. An undifferentiated 30-word brief would therefore omit evidence from many assignments even before a worker opened them.

## What the matcher could recognize

The scorer identified qualifying evidence for 413/437 field values in the full public narratives. Fourteen references yielded only ambiguous or insufficiently qualified lookalikes, ten had no recognized span, and 22 had multiple qualifying occurrences. The corresponding fictional counts were 396/456 supported, 57 lookalike-only, three without a recognized span and 30 with multiple qualifying occurrences. The fictional narratives were written to supply the requested facts. Their full-text shortfall illustrates the sensitivity of this scoring rule to cue wording. A person may resolve a paraphrase or infer a role the matcher missed. Conversely, a field value accompanied by a nearby matching cue can still be misattributed. Even the hindsight figure measures this operational definition of extractive availability.

## Reproduce

Use the pinned FormFactory inputs and the repository's CPU environment with NumPy 2.2.6 and scikit-learn 1.6.1. Run these commands from the repository root.

```sh
cd experiments/form-handoff/field-briefs
../../human-action-history/.local/venv/bin/python -m unittest -v test_briefs.py
../../human-action-history/.local/venv/bin/python study.py run
```

The evaluation verifies its source and split lock before routing any excerpt. Two runs produced byte-identical aggregate results. The complete per-field, pair, layout, source-ambiguity and length counts are available in [results.json](results.json). See the [prespecified design](design.md) and [source and environment lock](lock.json).
