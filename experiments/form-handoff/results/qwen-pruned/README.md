# Removing repeated edits improves field accuracy but leaves complete applications at zero

All 13 policies attempted the same 24 fresh, locally authored applications on the native FormFactory rental form. **None submitted a fully correct application.** Reducing the weight of repeated actions that left the form unchanged did improve the students' work. The relay-trained policies raised their mean exact field accuracy from 10.0% to 37.9%. The whole-session policies improved from 18.1% to 34.6%. [Frozen protocol](../../followup-design.md) · [Model, cohort and input fingerprints](design.json)

| Training data | Exact fields, mean of three fits | Native submissions across three fits | All 19 fields correct and submitted |
|---|---:|---:|---:|
| Base student, one fit | 8.8% | 0/24 | 0/24 |
| Original whole-session | 18.1% | 3/72 | 0/72 |
| Original relay | 10.0% | 1/72 | 0/72 |
| Pruned whole-session | 34.6% | 12/72 | 0/72 |
| Pruned relay | 37.9% | 16/72 | 0/72 |

The pruned students achieved 32.2%, 35.5% and 36.2% exact fields across the three whole-session fits. The relay fits achieved 31.8%, 41.0% and 41.0%. Within the same collection condition, the field gain was +16.5 percentage points for whole data (95% paired interval +13.0 to +19.9) and +27.9 points for relay data (+24.6 to +31.4). The pruned relay minus pruned whole field difference was +3.3 points (+0.1 to +6.3). These secondary intervals resample applicants within prose format and condition on the three fits. On the primary measure the lower bound for relay minus whole was −18.1 points for each seed. The study could not establish the illustrative ten-point tolerance. [Policy and paired results](summary.json) · [312 applicant–policy scores](scores.jsonl.gz)

Across the six raw policies, 413 of 4,272 field proposals changed the visible form. After pruning, 1,228 of 4,014 did. No-change proposals on the pet-description field fell from 2,721 to 248. Native submissions rose from four to 28 across the same policy–applicant combinations. A native submission still needs every reference value to match in order to count as complete.

Each arm retained its original 23 training applicants, 583 label slots per epoch and 438 optimizer updates per fit. Pruning kept one representative of a repeated no-change field/value while the form stayed in the same state. It preserved real edits and all selected submit labels, then repeated surviving targets within applicant to match the original training budget. This also increased the weight of early decisions. The original costs of collecting failed and repeated attempts remain. [Training target audit](target-audit.json)

This cohort uses four independently worded formats with six synthetic applicants in each. All reference rows passed a native submission test before evaluation. The comparison is paired on the new cohort. The 23 official held-out applicants from the earlier study informed the intervention. Reweighting removed one source of stalling. Complete, reliable independent execution still needs a stronger demonstration or learning recipe. [Earlier results](../qwen-rental/) · [Run the follow-up](../../README.md#follow-up-on-repeated-edits)
