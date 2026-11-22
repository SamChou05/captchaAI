# Does one more person help select a photo edit?

Across 86 repeated comparisons from 44 ordinary requests, adding one published ballot to a calibrated visual judge changed held-out agreement by **−0.58 percentage points** (95% request bootstrap with refitting, −6.40 to +7.65). The automated policy already selected the human editor when the evidence favored that choice. The extra vote changed very few selections. The estimates leave room for an effect in a larger study.

## What the lab measured

A Reddit user requested an edit. A community editor and an AI editor each produced a candidate. A separate study recruited 122 judges from two North American universities and an institution, roughly one-third professional image editors. After an example, the judge read the original request and inspected the source plus the two edits in randomized order. They could choose A, B or tie, ignoring watermarks, then confirm. The public file records the external judge’s preference. Requester satisfaction and downstream editor training were outside the reported experiment. Researchers at Adobe and academic collaborators later used the votes as an evaluation benchmark for automatic judging. [WACV paper, §5](https://openaccess.thecvf.com/content/WACV2026/papers/Collins_Understanding_Generative_AI_Capabilities_in_Everyday_Image_Editing_Tasks_WACV_2026_paper.pdf) · [Supplement, §G](https://openaccess.thecvf.com/content/WACV2026/supplemental/Collins_Understanding_Generative_AI_WACV_2026_supplemental.pdf) · [Survey code](https://huggingface.co/spaces/taesiri/PhotoshopRequest-Arena/blob/ee35a5cb1c2b3b6f2494192a8987cb6961465cbd/app.py) · [Follow-up](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/papers/V._Vision_Language_Models_Learn_to_Assess_Images_with_Specialists_WACVW_2026_paper.pdf)

The results browser releases **4,359 votes** across 3,534 comparison IDs. Counts of 2,877 human wins, 1,124 AI wins and 358 ties reproduce the published proportions. There are 2,819 single ballots, 615 pairs with two ballots, 90 with three and 10 with four. The CSV contains 393 distinct post IDs, while the paper describes 328 requests. We group by the actual post ID and exact comparison ID. The public row ID identifies the comparison. The app excludes previously rated indices for a login, with fallbacks on exhaustion or lookup failure. Its results export omits judge identifiers. Distinct start times on the same comparison are therefore plausible evidence of separate judgments. Rater-disjoint evaluation remains unverified, including across requests. [Pinned results release](https://huggingface.co/spaces/PSRDataset/PSR-Battle-Results/blob/a9b5784fad9f0e2b6a7d9169ececad8f4077bd0a/combined_human_ratings.csv) · [Sampling logic](https://huggingface.co/spaces/taesiri/PhotoshopRequest-Arena/blob/ee35a5cb1c2b3b6f2494192a8987cb6961465cbd/app.py#L165)

**The published benchmark has an unusually strong default.** Applying the AutoRATER follow-up’s rule (mode ≥50%, at least two votes ahead of runner-up) to the public CSV reproduces 452 qualifying comparisons and eight modal ties. Of 444 decisive cases, 366 favor the human edit. Always picking the known human candidate scores **82.43%**. The paper reports **78.15%** for Gemini 2.5 Pro and **78.38%** for its strongest specialist combination. Provenance is available to a lab that commissioned both candidates and hidden from the published visual judge. These are comparisons of decision policies with different information. Filtering on the outcome would inflate apparent reliability for a first ballot. We use all repeated cases in our chosen categories for the matched test below. [Follow-up, §4 and Table 2](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/papers/V._Vision_Language_Models_Learn_to_Assess_Images_with_Specialists_WACVW_2026_paper.pdf)

## Selecting an edit for another judge

We screened requests by description and original-only thumbnails, keeping 44 requests about animals, graphics, scenes and objects. Pairs with duplicate start times were excluded. All 86 eligible comparisons within those requests are included (75 with two ballots and 11 with three, totaling 183 ballots). Each comparison has fixed source and edit URLs, generator and request text. No asset hash spans multiple requests. We kept all 18 tie ballots. This is a purposive panel of ordinary subjects. Subjective requests and easily spotted failures both occur. The images are from the authors’ public CC BY-NC-SA 4.0 subset. [Image collection and terms](https://huggingface.co/datasets/PSRDataset/PSR_BattlePairs_Images/blob/main/README.md)

A Codex model in this chat (GPT-6 family, exact snapshot unspecified) estimated human preference from a short paraphrase, source and two edits sized up to 360 × 260, in shuffled order, four triples per sheet. It had seen the paper, aggregate frequencies and an original-only preview. It saw recurring requests across sheets. Individual outcomes, metadata giving the candidate origins, and model names were concealed. Source watermarks can give visual clues to provenance. The reader froze all predictions before scoring. The fixed readings support replay of the analysis. A fresh model read may vary. The original judges saw the full request in the survey UI. We found published aggregate model results and used this modern visual read for a paired comparison.

For each item, rotate through all ordered pairs of distinct ballots, revealing one and holding out the other. Average within item first. Agreement scores a win as 1, a loss as 0, and a held-out tie as ½ for either decision. Binary Brier measures expected squared probability error with ties broken at random. Ridge calibration with penalty 1 learns to predict the probability of a human-editor win from the visual forecast, generator family, task category and creativity. Its augmented version adds one ballot coded 0, ½ or 1. Each fit excludes all items from the target request. The 216 ordered ballot pairs represent 86 comparisons and 44 clusters.

| Selection policy | Held-out agreement | Brier ↓ |
|---|---:|---:|
| Always choose the human editor | 63.47% | 0.3653 |
| Copy one ballot, human editor on a tie | 67.93% | 0.2912 |
| Blind visual model | 72.19% | 0.1883 |
| Calibrated visual model only | 70.83% | 0.1849 |
| Calibrated visual model with metadata | 71.61% | 0.1904 |
| Same inputs plus one ballot | 71.03% | 0.1906 |

The additional ballot flips an expected 2.5 choices per 86, helping on 1.0 and hurting on 1.5. The fixed-prediction bootstrap gives [−3.23, +2.90] points. The wider interval in the headline resamples requests and refits both policies in each of 2,000 draws, excluding every copy of the held-out request. Three-way inter-ballot agreement is 64.34%. For 22 comparisons against GPT-4o edits, the calibrated policy rises from 59.09% to 61.36%, matching the raw visual judge. With both request and generator family held out of fitting, adding a ballot moves 68.70% to 71.22% overall. The raw visual judge still scores 72.19%. The family grouping includes GPT, Gemini, SeedEdit and a pooled group of other editors. All candidates come from the historical release. Comparisons always pit a human editor against an AI editor. The paired data leave open the value for comparing two current AI edits or estimating requester preferences.

## Routing and time

* **Spend 21 ballots across 86 cases.** Review the 21 least confident calibrated choices. Agreement is 71.03%, compared with 71.61% for full automation and 71.47% expected for 21 uniformly random reviews. The uncertainty policy slightly improves Brier (0.19036 to 0.18930). Its small probability improvement does not translate into better choices.
* **Find disputed decisions for an expert queue of 21.** In an exploratory second analysis, the automatic queue finds 48.81% held-out disagreement (ties count half). Paying one ballot on each of all 86 cases and ranking by the updated risk yields 48.00% (difference −0.81 points, refit interval [−17.95, +19.65]). This integrates 20,000 random choices of which ballot is first, with 128 simulations per bootstrap draw. Queue yield measures how often another judge disputes the initial selection. A successful expert intervention would require further evidence.
* **Burden.** Median logged time is 21.25 s (IQR 12.33–30.30) for 183 votes in the panel and 19.38 s across the entire release. Five panel votes took at most 5 s and zero took at most 2 s. The timer covers loading, reading, comparing, selecting and confirming, and can include pauses. First-use timing and the effect of dropping confirmation remain unmeasured. [Timer and final submission](https://huggingface.co/spaces/taesiri/PhotoshopRequest-Arena/blob/ee35a5cb1c2b3b6f2494192a8987cb6961465cbd/app.py#L287)

## Reproduce

Run in a fresh scratch directory copied from this folder. Python 3.12 and NumPy 2.5.4 suffice for the numeric analysis. The first run uses only numeric labels, anonymous request groups and frozen model predictions. The protocol was written before inspecting the panel outcomes. The refit bootstrap and expert queue were added after inspecting the primary result.

```sh
scratch=$(mktemp -d)
cp *.py *.json *.jsonl *.csv panel_sha256.txt "$scratch"/
cd "$scratch"
python3.12 -m venv .venv
.venv/bin/pip install numpy==2.5.4
export PYTHONPATH=.
cp results.json expected.json
.venv/bin/python analyze.py
cmp expected.json results.json
```

For the source audit, run `.venv/bin/python prepare.py` then `.venv/bin/python anonymize.py` in scratch. These retrieve the pinned public vote CSV and asset hash index, verify the source hash and reconstruct `pairs.jsonl` from the frozen `forecasts.csv`. Original identifiers and URLs used for joins remain transient or in the scratch mapping. The archive contains numeric outcomes, paraphrased tasks, forecasts, scripts and summaries. To reproduce the visual packet in scratch, install Pillow 13.0.0 and run `.venv/bin/python images.py` after preparation. It requests only the 211 unique individual assets of the selected comparisons and verifies the source digests. Check the 22 sheet hashes with `shasum -a 256 -c panel_sha256.txt`. Use only `questions.json` and `packet/` for a new blind read. The survey CSV and public images carry their original source terms. [Study collection](https://huggingface.co/collections/PSRDataset/psr-dataset)
