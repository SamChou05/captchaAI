# Did the click do the same thing?

**Keep this question for auditing GUI world models. Drop it as a verification game.** Researchers have asked people to judge whether a predicted screen reflects the requested action and retains the control needed next. In the closest public study with joinable labels, five live reviewers gave a decisive preference on **37 of 68** pairs where experts identified exactly one usable implementation. Their vote selected the usable version on **34/37**. Blinded Codex readers chose it on **29/37** from screenshots. Across all 68 cases, splitting ties gives **49.5 human successes and 49 model successes**. Training a selector on 32 human comparisons yielded **42.0/68** on held-out sites, against **41.5/68** with the same number of Codex comparisons. The first-time visitor's success and time remain open.

## Direct evidence from world-model labs

**ViMo asks the proposed question directly.** The participant sees a current screen, an action and a generated successor, and answers whether the action had the correct effect. Another question asks whether a specified next action is possible on the generated screen. The latter can distinguish a plausible calendar image from a calendar that contains the date the agent needs. A third question rates similarity to the actual successor. These are distinct evaluation targets. Seventy volunteers answered questionnaires covering 80 generated outputs, 20 from each of four models. [ViMo protocol](https://arxiv.org/html/2504.13936v2#A7.SS9), [sampling](https://arxiv.org/html/2504.13936v2#A1.SS4)

For instruction accuracy, the GPT-4o judge scored HTML-vision at 85.77% and ViMo at 75.39%. The human column gives 11.32% and 91.12%, respectively. **The columns use different cohorts.** The paper specifies 57 sampled test episodes across 19 apps, and its third automatic run on this split reproduces both ViMo scores in Table 1. The user study has 20 outputs per model. The public artifacts omit the sampled output IDs, automatic scores on those particular outputs and individual votes. Whether raters saw the same prompts for every generator is unresolved. The ordering differs across cohorts, leaving the item-level discrepancy unknown. The labels were used to evaluate the models. [Table 1](https://arxiv.org/html/2504.13936v2#S3.T1), [Table 11](https://arxiv.org/html/2504.13936v2#A2.T11), [release](https://github.com/ai-agents-2030/ViMo)

**Other labs already use automatic feedback.** GEBench had four experts score 100 outputs per generator for two image models. It reports Pearson r = 0.9892 against the VLM judge. The plotted figure shows ten points per generator, consistent with task aggregates across the ten tasks. I found no individual ratings or linked automatic judgments for those 200 images. Code2World uses automatic visual and action-consistency rewards for reinforcement learning, and Imagine to Act filters synthetic trajectories with a VLM before agent training. GUI-CC uses human checks to confirm the reference tasks can be executed. An incremental benefit from human transition labels in training remains to be measured. [GEBench, Section 4.3 and Figure 6](https://arxiv.org/html/2602.09007v1#S4.SS3), [figure](https://arxiv.org/html/2602.09007v1/figures/VLM-as-a-judge.png), [Code2World](https://arxiv.org/html/2602.09856v1), [Imagine to Act](https://arxiv.org/html/2610.05861v1), [GUI-CC](https://arxiv.org/html/2609.00048v1)

## A matched test on generated transitions

Interaction2Code generated HTML from a pair of screenshots specifying the desired interaction. Its generator had access to the successor, making this a test of **interaction recreation**. World models predict a successor from the current screen and action. The evaluation problem they share is deciding whether a generated change preserves the function of a known reference. The authors released binary usability and failure categories from four experienced frontend researchers, plus a separate five-person comparison of two versions. A win or loss requires at least three votes. All other outcomes are ties. Rater identities, overlap between reviewer groups, individual votes, time and skips are unavailable. The annotation tool shows highlighted reference images and opens the actual implementations for interaction. [Published study, Sections IV–V](https://arxiv.org/html/2411.03292v3), [judgment schema](https://github.com/WebPAI/Interaction2Code/tree/29d8af1572888d33b028ef001dc8452f9e88497b/human_evaluation), [annotation interface](https://github.com/WebPAI/Interaction2Code/blob/29d8af1572888d33b028ef001dc8452f9e88497b/human_evaluation/anno_compare.py)

We compared two outputs from **the same generator, Gemini-1.5 Flash**, using direct prompting and prompting with the interaction highlighted. The original archive includes source HTML and screenshots from before and 100 ms after a scripted click. Both versions have exactly one recorded click outcome for 261 of 374 reference interactions. A hash selected up to two per site, giving 166 transitions across 98 sites. The experts labeled both outputs usable on 61, neither on 37, and exactly one on 68. Among the last group, 49 favored marked prompting and 19 favored direct prompting. That known difference is a strong lab-side baseline. The reference action can include a hover, drag or native control. **Of 52 byte-identical generated before/after pairs, 21 were judged usable in the live protocol.** The stored screenshots give incomplete evidence for some judgments. [Original data](https://github.com/WebPAI/Interaction2Code#dataset-download), [capture routine](https://github.com/WebPAI/Interaction2Code/blob/29d8af1572888d33b028ef001dc8452f9e88497b/code/metric/metric_utils.py#L48)

| Selector | Usable choices among 68 | Among 37 with a decisive human preference |
|---|---:|---:|
| Closest final image by pixel error | 32 | 16 |
| Larger fraction of visibly changed pixels | 46 | 28.5 |
| Match words added and removed, Tesseract OCR | 40 | 24.5 |
| Larger DINOv3 feature change | 47 | 25 |
| Qwen3.5-9B, both pair orders | 37 | 23.5 |
| Qwen with the original reference highlights | 36.5 | 26 |
| Blinded Codex, forced choice | 49 | 29 |
| Original five-person vote, ties split | 49.5 | 34 |
| Always take the marked-prompt output | 49 | 27 |
| Replayed DOM change, marked fallback | 50 | 28 |
| Codex first choice, marked fallback on ties | 51 | 30 |
| Original five-person vote, marked fallback on ties | 56 | 34 |

Fractional counts split exact ties equally. The screenshot models saw both candidate transitions and the reference in rows, with before and after in columns. Candidate order was randomized for Codex and reversed for Qwen. Two Codex readers scored 38 pairs apiece with 8 overlapping cases and agreed on all 8 forced choices. We used the independent reader for the overlap. The second reader conducted this study, knew the selection criterion and aggregate counts, and saw the label-file schema before reading. The packets concealed the item IDs, mapping and keys. The exact model snapshots are unavailable. Both human and Codex judgments were decisive on 35 pairs, with **32 human and 28 model successes**. The human decisions include live interaction and a five-person vote. The model decisions use a fixed screenshot and one reading per selected item. A single novice's probability of selecting the usable output is unknown.

Of the **19 Codex mistakes**, the original human comparison identifies the usable version on seven, chooses the other on one and ties on eleven. Using the human decision and falling back to Codex on ties yields **54/68**, a gain of 7.4 percentage points [0.0, 15.7] over Codex alone. With an identical marked-output fallback, the human versus Codex gain is **7.4 points [−4.3, 19.4]**. A tie can reflect disagreement among five people. Counting it as an individual skip would misstate the study. The live reviews can help on individual disputed items, and the uncertainty allows a wide range of effects.

For a single implementation, an offline Chromium replay checking visible DOM state, text, native controls or dialogs matches **221/332** expert labels. A simple visible pixel change gets **207/332**. Qwen's strict screenshot judge says usable on only 3/332, yielding 141/332 correct. On the first 48 hash-ordered pairs, supplying generated HTML, available reference descriptions and a more permissive prompt gives 51/96, compared with 41/96 for the screenshot prompt. These controls receive different information. A true app-state oracle could check a specific expected value directly. The available source permits replaying the generated page and examining its DOM. The original site's internal state is outside this release.

## Learning to select a usable implementation on a new site

Five folds hold out whole sites. Each fit samples 32 training sites, one label per site, and repeats 50 times. We compare labels on the exact same training items with identical features and ridge penalties. The pairwise model scores feature differences and chooses a candidate. The metric is expert usability on the 68 pairs where selection matters. Reported fractions average fitted draws. Intervals resample held-out sites 5,000 times with the fits fixed. A published human comparison costs five votes, and the human time for one expert label is unknown.

| Matched training items, 32 comparisons from pairs with one usable version | Five-person label | Codex first choice | DOM-derived choice |
|---|---:|---:|---:|
| Screenshot features | 42.0/68 | 41.5/68 | 42.9/68 |
| Add DOM features and prompt identity | 44.8/68 | 45.4/68 | 47.2/68 |
| Use just Codex choice, DOM change and prompt identity | 48.6/68 | 49.0/68 | 45.9/68 |

The first row gains **0.7 percentage points [−8.3, 10.1]** from human supervision over Codex. On the 19 Codex errors the screen-only students recover 9.0 versus 7.0 after human versus Codex supervision. Their overall scores trail always selecting the marked prompt. The matched experiment uses expert labels to identify the 68 pairs with exactly one usable option, spanning 57 sites. This is a retrospective subset. [Matched results](matched.json)

Sampling from the full 166-pair set, the closest analogue of **one yes/no tap** gives a single implementation's usability as a training label. With 32 labels, a screenshot-based head selects the usable version on **36.7/68** against **44.0/68** with labels from a simple visible-change rule (difference −10.8 points [−16.3, −5.1]). With DOM and method identity as features, expert supervision gets 42.6 against 46.2 with DOM-derived labels. A simpler head restricted to DOM activity and method identity reaches 46.5 with expert labels. Eight-label fits and the subset where both screens visibly change are in the full report. These are held-out reviewer prediction and reranking results. Generator or agent-policy improvements would require separate training and evaluation. [Full results](results.json)

**A fresh test should use actual world-model outputs.** Show the current screen and a specific action, followed by the predicted result. Ask whether the intended change happened, with yes, no, unsure and skip. Independently audit against the real successor and an explicit state assertion when available. Measure first-attempt success and time on the same items as a screenshot model, including cases where a plausible screen changes the wrong value. The stronger potential lab decision is whether the next task action remains possible. Test whether a small number of those judgments improves rollout selection on new apps beyond a direct state check and a vision judge. The current public data support evaluation and leave the cold one-tap and training questions open.

## Reproduce

Run `python report.py` and `python matched.py` in this directory with NumPy and SciPy. They refit the models from the frozen measurements and reader answers. The primary design predates examining per-item scores. The Codex comparison, highlighted-reference repeat, DINO features, compact head, source-aware check, matched training and hybrid decision rules were added during exploration. [Plan](PLAN.md), [item features and labels](items.json), [model outputs](vision.jsonl), [reader packets](packet.py)

To rebuild source measurements, run in a scratch copy with the Python scripts and `dom.cjs`. Use Python 3.12, requests, Pillow, Tesseract 5.5.3, torch, torchvision, timm, safetensors and MLX-VLM 0.7.12 on Apple Silicon. Set `QWEN` and `DINO` to the local checkpoints. For the DOM check use Playwright Core on `NODE_PATH` and Chromium in `CHART_BROWSER`. It opens each generated HTML in an offline, isolated context with requests blocked, clicks `interact1` and compares state after 200 ms. The screenshot reader uses 512×304 tiles. Tesseract reads up to 1400×1000 and the pixel rules use 160×96 images. [Qwen weights](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631), [DINOv3-L weights](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m)

```sh
python archive.py
python prepare.py
python ocr.py
python features.py
python highlight.py
node dom.cjs
python vision.py "$QWEN" --extended
python vision.py "$QWEN" --highlight
python embed.py "$DINO"
python packet.py
# Supply the archived blind/one/answers.csv and blind/two/answers.csv
python report.py
python matched.py
```

The download reads selected byte ranges from the authors' Drive ZIP. All 1,591 extracted files passed their source CRC checks. The 896 model responses were matched to the prescribed items and conditions. Source screenshots, HTML and OCR text stay in the scratch workspace `/private/tmp/lab-first/gui-world`. The archive here contains model outputs, summaries, labels and reproduction scripts. The result JSONs reproduced byte for byte from those measurements.
