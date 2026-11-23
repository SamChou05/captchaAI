# Assigning every rental field improved field accuracy, yet no student completed an application

Independent model workers supplied values for **380/437 correct training fields (87.0%)**. Assembling those values produced **1/23 fully correct forms**, the same count as the unrestricted whole-session and relay teachers. When trained on the assembled data and asked to act alone, the three students averaged **41.2% correct fields**. Each completed **0/24 applications**. [Collection results](collection.json) · [Student results](summary.json)

## What the student could do alone

Each Qwen2.5-0.5B student started from a blank form and chose its own fields, values and submit action. All policies faced the same 24 held-out synthetic applicants across four narrative formats. Each fit used 583 slots per epoch and 438 optimizer updates. The base model had one evaluation. Each trained row shows the same three seeds in order. [Frozen protocol](../design.md) · [Pruning controls](../../results/qwen-pruned/) · [Expert control](../../expert-control/results/)

| Student training data | Correct fields / 456 by seed (7, 17, 27) | Mean field accuracy | Browser-accepted submissions | Fully correct applications |
|---|---:|---:|---:|---:|
| Untrained base | 40 (one model) | 8.8% | 0/24 | 0/24 |
| Unrestricted whole session | 29, 115, 104 | 18.1% | 3/72 | 0/72 |
| Unrestricted relay | 69, 35, 33 | 10.0% | 1/72 | 0/72 |
| Pruned whole session | 147, 162, 165 | 34.6% | 12/72 | 0/72 |
| Pruned relay | 145, 187, 187 | 37.9% | 16/72 | 0/72 |
| **Assigned fields** | **157, 223, 184** | **41.2%** | **12/72** | **0/72** |
| Answer-key demonstrations | 324, 330, 326 | 71.6% | 52/72 | 0/72 |

The assigned students hit the 30-proposal cap in **55/72 episodes**. They attempted submission in the other 17, and the browser accepted 12. Their best accepted form reached **18/19**. Seed 17 supplied a nonempty ZIP code that passed browser validation and failed the reference check. It got all 18 other fields right. [Applicant and field grades](scores.jsonl.gz)

The gain over unrestricted relay was **31.2 percentage points** in exact fields (paired 95% interval **23.4 to 39.2**). The exploratory comparison with pruned relay was **+3.3 points** (**−2.85 to +9.65**), compatible with a modest loss or gain. The gap to answer-key training was **−30.4 points** (**−38.1 to −22.5**). These secondary intervals resample the 24 applicants within narrative format, average matched seeds, and condition on these fits and this training collection. The evaluation cohort was reused from both earlier studies. For exact completion, the one-sided lower bound was **−18.1 points per seed**, simultaneous across the three fits within each prespecified control comparison. The observed zeros leave an illustrative ten-point noninferiority margin unresolved. [Prespecified contrasts](summary.json) · [Pruned applicant scores](../../results/qwen-pruned/scores.jsonl.gz)

## What the independent workers demonstrated

On the same 23 training applicants, the scheduler assigned all 437 fields in form order and issued all 23 submits. The Qwen3-4B workers supplied 437 values across 230 jobs. The assembled trajectories therefore include both model-generated values and a script-generated plan. All three unprivileged collection methods solved the same single applicant. [Collection grades and work by job](collection.json)

| Collection method | Correct fields / 437 | Browser-accepted submits / 23 | Fully correct applications / 23 |
|---|---:|---:|---:|
| Unrestricted whole session | 233 | 8 | 1 |
| Unrestricted two-action relay | 260 | 9 | 1 |
| Assigned fields | 380 | 23 | 1 |
| Script with answer key | 437 | 23 | 23 |

Each job displayed the full applicant narrative for one or two assigned fields. The median assignment contained **151 visible words** and the 90th percentile contained 169. The inference worker read a fresh prompt for each value. Its 138,924 input tokens included 103,987 narrative tokens, or 19 presentations of each applicant's narrative. Those counts measure the simulated reading burden. Visitor comprehension, completion time and cost remain open. [Worker design](../design.md) · [Input counts](collection.json)

## Reproduce

From the repository root with the model and browser dependencies prepared, run the following commands. The design fingerprint is 3efb562e6fb5fdf7. An independent audit regraded all 23 assembled training forms and all 72 final student prediction sets, then reconciled every student field and explicit submission with the browser traces and compact export. [Frozen inputs](../design.json) · [Environment setup](../../README.md)

~~~sh
node experiments/form-handoff/assigned-fields/run.cjs --collect
node experiments/form-handoff/assigned-fields/run.cjs --students
python3 experiments/form-handoff/assigned-fields/export.py --out experiments/form-handoff/assigned-fields/results
~~~
