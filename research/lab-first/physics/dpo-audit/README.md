# Do the reconstructed preferences match PhyWorld’s DPO examples?

**The public data reproduce the clip-scoring formula and closely approximate the first pairing stage. Exact membership of the 1,000 training and 579 held-out pairs remains unverified.** Treat earlier same-prompt substitution tests as evaluations of the scoring recipe. For an analysis aligned to the paper’s within-group condition, additionally require evidence that a retained respondent saw both candidates on one comparison screen. That leaves **48/116 Veo–Wan, 31/101 LTX and 26/95 Cosmos pairs** that also meet the score and rater thresholds. Estimates on these subsets concern possible T1 candidates. [Cohort alignment](alignment.json) · [PhyWorld §3.2 and Tables 1–2](https://arxiv.org/html/2605.19242v1#S3.SS2)

## What the authors made public

PhyWorld uses PhyGround’s 2,000 videos, 250 prompts and eight rated generators. Its clip score averages each complete rater’s sum of three 1–5 responses for semantic alignment (SA), physical temporal validity (PTV) and object persistence. Per-law ratings are outside that sum. Each candidate in an admitted pair needs at least two complete raters, and the winner must lead by ≥1 point on the 3–15 sum. The minimum numerical evidence is therefore twelve axis responses across the two clips. Ratings are reused across pairs. The original interface collected separate absolute ratings while people saw a set of generated clips. The winner is derived from the scores. [Scoring and pairing](https://arxiv.org/html/2605.19242v1#S3.SS2) · [Original annotation interface](https://github.com/NU-World-Model-Embodied-AI/PhyGround/blob/c46e151acf5cadf85810e49bbeb556e2774cf729/evals/human_eval/screenshots/07_rate_group.png)

I checked both PhyWorld GitHub branches, all 14 public commit trees, tags and releases, the model Hub files, PhyGround’s dataset and code, and an earlier anonymous release. The PhyWorld repository contains inference code and a 17-prompt demonstration. Its Hub contains model weights and configuration. The sibling dataset’s `annotations/manifest.json` indexes **annotators**. No published pair IDs, split assignment, event-class mapping or round-4 sampling seed surfaced. The anonymous and named datasets have identical annotation trees. Their alternate prompt tables differ only in the law list for prompt 158, leaving all three-axis scores unaffected. [Inventory and revisions](release.json) · [PhyWorld code](https://github.com/NU-World-Model-Embodied-AI/PhyWorld/tree/38a61a08be5d2841dbd17d3406c6a9687352af2c) · [Model files](https://huggingface.co/NU-World-Model-Embodied-AI/phyworld/tree/888b77522ae2de7a5f204c6966fdef6ec9ae701b) · [PhyGround annotations](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground/tree/daafe35165db3c3f6832d92039c9ae8d6808274a/annotations) · [Anonymous release](https://huggingface.co/datasets/anonymouscla/phyground/tree/c1e273ede5234476eebb0df7f4990c8dc921930c)

The paper describes 3,324 T1 pairs, with 579 reserved on 42 prompts. The 2,745 remaining pairs fall to 2,202 after checks for locally available conditioning frames. The final 1,000 draw uses fixed quotas of 513 collision/rebound, 93 destruction/deformation, 168 fluid, 68 shadow/reflection, 13 chain, 75 rolling/sliding, 55 throwing and 15 unclassified pairs. All 250 public conditioning-image filenames match the 250 rated prompt stems. The historical set of missing files and the selected bytes at training time are unknown. The reported prompt split of 171/40/42 totals 253, while the release has 250 unique IDs, texts and stems. Table 1 also lists 245 groups for the 42-prompt holdout, although there is only one law set per public prompt. There are **1.14 × 10⁴⁶** subsets of 42 public prompts with exactly 579 eligible display occurrences under our reconstruction. This exact subset count uses those two constraints alone. Picking a split with matching counts would leave its identity unresolved. [Published funnel](https://arxiv.org/html/2605.19242v1#S3.SS2) · [First images](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground/tree/daafe35165db3c3f6832d92039c9ae8d6808274a/first_images) · [Subset computation](alignment.py)

## Which models could form a pair?

The authors distinguish a **cross-group** union of raters for the clip score from **within-group** pair enumeration. They also describe 250 prompt/law groups. The annotation code creates a new group UUID for one rater’s display of up to three generators, avoids reassigning an active or completed prompt to that person, and stores group IDs in SQLite. The public JSON omits those IDs. We infer displays by rater × prompt. Every such group has one to three clips and each person rated each clip at most once. The 4,576 records contain 4,573 complete general triples. There are 1,540 inferred displays, with 1,498 complete triplets, 37 pairs and five singletons after removing incomplete triples. We average complete scores per clip across all displays, then orient each potential pair of displayed clips by its signed aggregate difference. [Assignment code](https://github.com/NU-World-Model-Embodied-AI/PhyGround/blob/c46e151acf5cadf85810e49bbeb556e2774cf729/evals/human_eval/assign.py#L125) · [Display configuration](https://github.com/NU-World-Model-Embodied-AI/PhyGround/blob/c46e151acf5cadf85810e49bbeb556e2774cf729/evals/human_eval/config.py#L58) · [Database alignment note](https://github.com/NU-World-Model-Embodied-AI/PhyGround/blob/c46e151acf5cadf85810e49bbeb556e2774cf729/evals/human_eval/check_db_json_alignment.py)

| Pairing unit | Candidates | Ties | Below margin | Too few raters after margin | Eligible |
|---|---:|---:|---:|---:|---:|
| Paper T1, initial count implied by disjoint exclusions | 4,525 | 203 | 730 | 268 | 3,324 |
| Each inferred complete display occurrence | 4,531 | 203 | 731 | 264 | **3,333** |
| Unique pairs sharing a complete display | 3,672 | 167 | 567 | 264 | **2,674** |
| All eight generators within each prompt | 7,000 | 320 | 985 | 961 | **4,734** |

The inferred display funnel is nine above the published total (+0.27%). Including incomplete records as evidence of exposure gives 3,335. Direct floating-point subtraction gives 3,331 on complete records because two boundary cases fall below 1 numerically. We use exact rational thresholds. Inferred displays are the closest match among the tested definitions, with 659 repeated eligible pair occurrences. Matching counts alone cannot prove the authors retained repeated pairs. The raw display UUIDs and a pair manifest would resolve the distinction. [Funnel](funnel.json) · [All candidate pairs and flags](candidate_pairs.csv.gz)

Of the 4,734 unrestricted eligible pairs, **2,058 (43.47%) lack any shared retained rater**, and two additional pairs share only an incomplete record. For example, prompt 21 concerns a chef pouring from a bowl into a pot. The Cosmos 14B clip leads Cosmos 2B by 6⅔ points, with two and three complete raters respectively. Their rater sets are disjoint. This satisfies the numerical rule and the broad prompt/law interpretation, while failing the inferred common-display condition. An earlier co-display before quality filtering is unobservable. The paper’s near-matching funnel and explicit ban on crossing groups favor the display interpretation. The exact number of their training pairs without common exposure is unknown. [Per-generator and study alignment](alignment.json)

| Earlier panel | Pairs | Shared complete rater | Pass margin and rater filters | Both conditions |
|---|---:|---:|---:|---:|
| Veo–Wan | 116 | 64 | 89 | **48** |
| LTX | 101 | 37 | 82 | **31** |
| Cosmos | 95 | 35 | 75 | **26** |

The replication counts follow its exclusion of prompt IDs 52 and 66. All original cohort counts are also in the alignment file. These are candidate-bank overlaps, before the rater partitions used in the substitution experiments.

## Which criterion changes a training label?

Hold the complete-triple raters fixed. Drop one criterion and multiply the remaining two-axis sum by 3/2. A threshold of 2/3 on the two-axis difference then corresponds to the original one-point threshold. Counts below use display occurrences. “Lost” means the original pair falls below the adjusted margin, including ties. “Reversed” means still eligible with the opposite winner. Newly eligible pairs come from the original excluded pool. [Scaled, unscaled and unique-pair ablations](funnel.json)

| Dropped | Original pairs lost | Retained reversals | Newly eligible | New total | Original decisions changed |
|---|---:|---:|---:|---:|---:|
| Semantic alignment | 367 | 24 | 372 | 3,338 | 391/3,333 (11.73%) |
| Temporal validity | 354 | 11 | 290 | 3,269 | 365/3,333 (10.95%) |
| Object persistence | 377 | 16 | 342 | 3,298 | 393/3,333 (11.79%) |

Dropping PTV flips the sign on 46 of the original pairs and ties 74. Only 11 reversed pairs still clear the margin. Across all three leave-one-out comparisons, 955/3,333 pairs (28.65%) lose eligibility or reverse at least once. For 51/3,333 (1.53%) an omission leads to a retained reversal. The principal effect is which examples enter the training pool. These numbers concern reconstructed T1, with final class quotas and generator effects unobserved.

## How often does an independent rater support the winner?

Withhold the person who rated both clips in a display from **both** score calculations. The common cohort contains 1,243 display occurrences, 791 unique pairs, 158 prompts and 286 validation raters, with at least two other raters available on each side. Draw one or two discovery raters per clip and apply the margin before examining the reserved person’s three-axis score difference. Enumerate all possible panel choices. Agreement gives a tied validation half credit. Both candidates may share a discovery rater. The validation person is excluded from both discovery panels for that comparison. [Held-out results](heldout.json)

| Raters per clip | Minimum margin | Yield on common cohort | Agreement [95% interval] | Held-out reversal |
|---:|---:|---:|---:|---:|
| 1 | 1 | 89.80% | 60.66% [57.72, 63.83] | 31.22% |
| 2 | 1 | 83.74% | 65.18% [61.42, 69.05] | 26.83% |
| 2 | 2 | 60.64% | 68.36% [63.99, 72.65] | 24.16% |
| 2 | 3 | 42.00% | 69.70% [64.50, 74.96] | 22.44% |
| 2 | 4 | 26.62% | 72.39% [66.36, 78.04] | 21.29% |

At a fixed 83.74% yield, a second reviewer on each clip improved agreement by **4.09 points [2.69, 5.52]** over one reviewer selecting the strongest margins. Keeping PTV in the two-reviewer score added **0.75 points [−0.37, 1.81]** over dropping it at the same yield. The effects of retaining SA and persistence were +0.06 and +0.51 points. At a stricter 42.00% yield, retaining persistence added 3.10 points [1.24, 5.10] and retaining PTV changed agreement by −0.39 [−2.33, +1.46]. In the full reconstructed pool, raising the margin from one to three reduces eligible occurrences from 3,333 to 1,632. Requiring at least three raters per clip at margin one leaves 959. [Equal-yield comparison](equal_yield.json) · [Source eligibility](funnel.json)

Only **58 unique co-displayed pairs from 19 prompts** support two disjoint panels of two raters per clip. We enumerate all assignments disjoint across panels, giving each pair equal weight. Conditional on the first panel admitting a winner at margin one, the second independently admits the same winner **61.48%**, the opposite **24.12%**, and neither **14.40%**. At margin three, a reversal clearing the same threshold falls to 6.32%, while 45.16% reproduce the same margin-qualified winner. The remaining outcomes fall below that larger threshold. The subset is small and unusually heavily rated. The estimates address reproducibility of a training label. They cannot establish the effect on generator quality of training with one fewer criterion. [Disjoint panels](panels.json)

## Reproduce

Run `bash run.sh` in a scratch copy with Python 3.12 and NumPy 2.3.5. The compact table contains public anonymous rater indices, prompt IDs, generator indices and the three general ratings, with 0 denoting a missing axis. Earlier cohorts are stored as pairs of model names and prompt IDs. To rematerialize from source, set `PHYGROUND` to the pinned dataset directory containing `prompts/phyground.json` and `annotations/annotator_*.json`, then run `bash run.sh --rebuild`. The files are available locally at `/private/tmp/lab-first/physics-events`. No models or videos are required. We checked all 352 input annotations against the source Git blob hashes. Rebuilding from JSON reproduced the compact table, candidate ledger and all five numerical reports byte for byte. A separate rational-arithmetic implementation verifies the funnel, criterion ablations and held-out agreement, and a brute-force fixture verifies disjoint panels. Intervals resample prompts (4,000 draws, 5,000 for panels), conditioning on the original participants. The held-out report also gives a sensitivity resampling validation raters and prompts together. [Protocol](PLAN.md) · [Verification](verify.py) · [PhyGround by Lin et al., CC BY 4.0](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground)
