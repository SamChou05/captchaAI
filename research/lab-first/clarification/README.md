# Can an outside judge predict what a searcher will click?

**Verdict.** For deciding which interpretation to offer, the available evidence favors collecting feedback during the search itself. Adding the crowd’s highest-rated answer to a click-trained model with two contemporary LLMs changed the share of actual clicks it predicted by −0.7 percentage points (95% interval −1.7 to +0.5). Authentic clicks carried some information to another menu for the same query. Their benefit was clearest for estimating probabilities across possible answers. A bystander’s direct prediction of another person's choice is still an open experiment.

Bing’s clarification buttons reveal something a bystander may have little basis to guess. For the query “how to scan a document using printer,” Bing offered Canon, Brother and HP. HP received 75% of clicks. A different set of searchers saw Brother, Canon and HP, and HP received 67%. Independent crowd assessments gave every button 4/5 on both menus. A person can judge all three brands equally relevant while owning just one of them. This example was selected after inspection. The release records button clicks and omits which printer anyone owned. [Bing records](https://github.com/microsoft/MIMICS/blob/6450e8143bd380505bbf047822e41a2a3a2b474f/data/MIMICS-ClickExplore.tsv) · [Matched ratings](https://github.com/Leila-Ta/MIMICS-Duo/blob/21c54380fda266ec243bcb38405fa385e475cbaf/Data/Task2-QualityLabelling.tsv)

## What the labs used

- Microsoft Research and Bing displayed clarification menus to real searchers. Selecting a button led to the refined results. They trained a ranking model on clicks from 137,392 queries and evaluated it on 3,925 disjoint queries. Selecting a menu with their best ranker yielded **106.18% higher historical engagement** relative to the original selection algorithm, versus 67.27% for the ranker without their learned representation. This was replay on held-out queries. The comparison varies the model architecture and uses real clicks throughout. The public exploration data come from different sets of Bing users shown alternative menus for the same query in September 2019. [Microsoft, Tables 7–8](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/05/SIGIR_2020___Analyzing_Clarification_in_Web_Search.pdf) · [MIMICS sampling, §3.2](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/06/CIKM_2020___Clarification_Data-7.pdf)
- The MIMICS-Duo researchers matched 1,034 menus for 306 queries to crowd assessments. Workers read eight result summaries, then rated all menus, graded the quality of one menu and its answers, or assessed attributes such as intent coverage. Tasks included attention checks, took at least 90 seconds to qualify, and used three or more workers until majority agreement. The researchers report spending $9,880 across the tasks. Published answer-quality ratings had Spearman ρ = 0.032 with logged answer click shares. The release contains consensus ratings. It leaves individual workers’ choices, single-gesture duration and the behavior of first-time visitors unmeasured. [Duo protocol and results, §§4–5](https://arxiv.org/abs/2206.04417) · [Original surveys](https://github.com/Leila-Ta/MIMICS-Duo/tree/main/Surveys)
- A 2024 follow-up reported that giving GPT-3.5 four crowd ratings per menu improved selection of the highest-engagement menu from **34.6% to 46.0%** at temperature zero. The ratings covered overall quality, diversity, coverage and answer order. A 2025 study evaluated GPT-4o, Claude 3, Command R and Mistral against crowd consensus, substituting the consensus for selected cases in a simulated review workflow. We reuse those models’ published predictions and score against Bing behavior. The studies establish historical research use and academic annotation spend. Current purchasing interest is unknown. [2024 Table 6](https://www.johannetrippas.com/papers/tavakoli2024online.pdf) · [2025 methods](https://arxiv.org/abs/2507.00543)

## Held-out decisions

We kept all 306 Duo queries, including ties. Bing’s engagement value is a bucket from 0 to 10, with zero meaning no clicks. For **menu selection** we credit picking any menu in the highest bucket. For **answer selection** we score a choice by its conditional share of clicks on the menu as originally displayed. This measures agreement with a random recorded click. We average menus within each query, then queries equally. Of 503 menus with clicks, 375 put all click mass on one answer. The query sample was deliberately chosen for variation in engagement. Absolute CTRs, population prevalence and effects of changing a menu’s order are outside the measurements.

| Signal | Highest-engagement menu, 306 queries | Share of clicks on selected answer, 503 menus |
|---|---:|---:|
| Uniform choice | 33.2% | 32.3% |
| Highest crowd rating | 36.5% | 35.3% |
| Qwen3.5-9B forecast | 41.0% | 45.3% |
| Gemma 4 12B forecast | 36.8% | 47.4% |
| Click-trained specialists | 41.2% | 50.6% |
| Automatic ensemble | 38.9% | 51.6% |
| Ensemble plus crowd favorite | 35.8% | 50.9% |
| Ensemble plus full crowd ratings | 35.6% | 51.1% |

The specialists use structural gradient boosting and a lexical ridge model trained on **51,110 other ClickExplore queries**, excluding the families in Duo and the reserve. The LLMs predicted user behavior from the query, question and ordered answers, without labels. We showed the menus in two opposite shuffled orders for menu selection and kept the original position of every answer. For menus the ensemble also uses the 2025 models’ mean predicted quality ratings. A ridge conditional logistic model combines signals, holding out one of five family folds. Families use the first non-stopword with digits normalized, grouping obvious variants and leaving some topical overlap possible. All decision models exclude impression levels. Pretraining exposure to the public benchmark is unknown. Intervals use 5,000 paired bootstrap draws of families conditional on fixed fitted predictions and empirical click shares.

We derived a **favorite** by selecting the highest consensus star rating and averaging over uniform tie breaks. Each prediction gets one selected favorite. Only 163/306 queries and 140/503 clicked menus have a unique crowd favorite. This tests compression of a multi-worker judgment. The three-or-more raters saw search summaries that the local models did not receive. Adding the favorite changed menu accuracy by −3.1 points (−5.0 to −0.8). For answers, even the full rating profile added −0.5 points (−1.4 to +0.3). Choosing the leftmost answer captures 48.5% of clicks. Results persist among 479 clicked Duo menus with a unique exact match in the original Microsoft release, including answer order and click distribution.

**Checking the 2024 result.** An exploratory matched prompt comparison kept one fixed shuffled order across all conditions. Qwen selected the top menu **39.3%** of the time with no hints, **31.4%** with the four human ratings (−7.9 points, −13.6 to −1.3), and **38.1%** with GPT‑4o ratings in the same format. The 2024 model scored each menu separately. We asked Qwen to choose from a list. Scoring the authors’ posted GPT‑3.5 temperature-zero augmented predictions on all 306 queries with uniform tie-breaking yields 37.1%. The public predictions cover the augmented arm, limiting direct reproduction of their reported 11.4-point lift. [Released GPT‑3.5 prompts and predictions](https://github.com/Leila-Ta/On_Off-Eval-Search_Clarification/tree/0945448a0821202f65f47c6a227c5818d14c08da/GPT3Data)

## One click from someone who actually searched

ClickExplore reports conditional answer probabilities. We choose a single ordered pair of different menus per query by hash. Both must have clicks, unique answer texts within a menu and at least two exact answer texts in common. We sum over possible source clicks weighted by the source distribution. Each prediction sees just one realized source answer. The target is a click on the second menu, shown to a different group of searchers. The comparison includes both menus’ text, order, model scores and shared answers before observing the click. A source answer missing from the target gives no identity match. This measures the expected information in one historic click for a **new searcher with the same query**. The logs omit individual traces, absolute click counts, timing and intent. Eligibility requires both menus to have received clicks.

Among **75 linked Duo queries**, the automatic model captured 49.6% of target clicks, 49.4% with the source crowd favorite, and 50.4% with a genuine source click (gain 0.8 points, −4.0 to +5.6). The direct comparison is imprecise. We froze a separate sample of 600 queries from other ClickExplore families, and two pairs had invalid conditional distributions. Transferring the Duo-fitted model to the remaining **598** gave 51.5% → 52.4% (+1.0 points, −1.2 to +3.1) with a genuine click. Brier fell from 0.6006 to 0.5994 (difference −0.0012, −0.0078 to +0.0057). In the 268 pairs with high impressions on both menus, the gain was 2.6 points (+0.3 to +5.0), and Brier fell by 0.0103 (0.0020 to 0.0189). The smaller direct comparison with crowd labels and the larger checks answer different questions. Crowd labels are available on Duo.

In a larger exploratory check, we excluded the families from both preceding samples, retrained the structural and lexical specialists on 28,776 disjoint queries and used five-fold family holdout for calibration on **5,999** additional query pairs. **Brier fell from 0.6128 to 0.6042** with the identity of one source click (reduction 0.0086, 95% interval 0.0064 to 0.0108). Providing only its displayed position reduced Brier by 0.0003 (−0.0004 to 0.0011). When every shared answer changed position, the identity gain was 0.0126 (0.0071 to 0.0179) over 1,345 queries. The gain in target click share captured by the predicted top answer was **0.61 percentage points** (−0.10 to 1.31). This larger analysis uses the two click specialists. The smaller samples include the two local LLMs. The 5,999 pairs had been available to the specialist training pool in the first analysis, and all their families were excluded before refitting for this check.

## What a short study would need to establish

With consent, present a real searcher’s own query and offered refinements. Record their tap, including “none,” the displayed order and a separate task-completion outcome. Show independent visitors the same menu and ask which option they expect the searcher to select. Compare the two types of response on held-out searchers, screen positions and query families, using the automatic model as baseline. Score click prediction and task success separately. A click identifies a chosen refinement, and the query alone can support several valid intents. A known intended answer for checking a visitor would need to come from additional context. The public data support neither a unique correct answer nor a measured first-time human advantage for this proposed gesture.

## Reproduce

`python3 analyze.py` in this folder downloads seven pinned public files to `CLARIFY_CACHE` (default `/private/tmp/lab-first/search-clarification`), checks their SHA-256 digests, joins the recorded model predictions from `scores.npz` and writes `results.json` in the cache. Python 3.11+, NumPy and SciPy suffice. `python3 more.py` after that reproduces the larger behavior-only check in `more.json` with scikit-learn 1.9.1. Each metric array contains the primary top-choice score, a secondary score and expected multiclass Brier. The secondary score for menus is selected engagement bucket divided by maximum bucket, for answers it credits any modal answer. Differences include the point estimate and 95% bounds, relative to the automatic model.

We rebuilt the public inputs and both question manifests in a fresh cache. The click-specialist scores and both final result files reproduced byte-for-byte. On 20 hash-selected prompts native single-example decoding agreed with batched choices on 20/20 for Qwen and 19/20 for Gemma. Quantization and batching can affect close decisions. The archive contains opaque IDs and model scores. Original queries and click labels are downloaded from the authors.

To rebuild automatic predictions on Apple Silicon with MLX 0.32.4 and mlx-vlm 0.7.12, set `QWEN` and `GEMMA` to the local 4-bit checkpoint directories. Inference uses the first token scores of the valid option letters with thinking disabled. The public 2025 model ratings come from raw temperature-zero prediction files. Their summary workbook for coverage repeats the answer-order workbook, so we use the original prediction text. [Qwen3.5-9B](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [Gemma 4 12B](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) · [2025 predictions](https://github.com/Leila-Ta/HITL-Framework-Search-Clarification/tree/4f253e992c0823f69e33c7404cfec9d430b4c4a4/Result)

```sh
clarify_code="$PWD"
export CLARIFY_CACHE="$(mktemp -d)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
python3 data.py
python3 features.py
python3 specialist.py
cd "$CLARIFY_CACHE"
python3 "$clarify_code/llm.py" "$QWEN" qwen
python3 "$clarify_code/llm.py" "$GEMMA" gemma
cd hints
python3 "$clarify_code/llm.py" "$QWEN" qwen
python3 "$clarify_code/analyze.py" --rebuild
python3 "$clarify_code/more.py"
```
