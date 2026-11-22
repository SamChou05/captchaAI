# None, a few, or many?

**Start with the [two-generator replication](REPLICATION.md).** After seeing six earlier pictures from each scene with automatically derived labels, a blinded model matched the two-person key about as often as another person. The first human judgment on an unseen rendering helped predict what another person saw. Additional examples produced limited gains in selection or transfer.

**A real single-choice annotation from Google DeepMind.** In GeckoNum Task 2, a person looks at an image and selects the description that best matches it. For a cake, the answers describe no candles, a few candles or many candles. The original instructions tell people to estimate quickly. The screen uses radio buttons with a submit action. A shorter game could ask “How many candles are on the cake?” and display **None / A few / Many**. A person’s choice reveals how a vague quantity came across. The published downstream use for this task is evaluating generative models. The PaLiGemma training study in the same paper used numerical answers from Task 1. [Original instructions](https://arxiv.org/html/2406.14774v2/est_rater1_cropped.png) · [Study interface](https://arxiv.org/html/2406.14774v2/est_rater2_cropped.png) · [Paper](https://arxiv.org/html/2406.14774v2)

## Do people agree more often than models?

The original study had five trained raters per output. We took all available one-category prompts for three generators. There are eight contexts, each with three intended quantities and five seeds. The sample has 120 Imagen-D images, 119 Muse-B images (one absent in the public bucket), and 120 DALL·E 3 images. We observed the first two generators before selecting the third as a replication. We show the same named contexts for the third generator using fresh images. The count of distinct contexts limits generalization.

If two people choose the same description, we compare a third independent person's response and model selections to that key. We average over all draws of reviewers without replacement. The models see the source image and a menu reconstructed from the original answer text, with the intended category hidden. A second procedure asks Qwen whether the object is present and to estimate its numerical count. We use the cutoff fitted to the earlier Imagen-D ratings to convert its estimate into few or many.

| Generator | Coverage of agreeing keys | Fresh person | Codex menu | Qwen menu | Qwen count + presence + fitted threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse-B | 87.7% | 93.0% | 66.3% | 64.8% | 82.5% |
| DALL·E 3 | 88.8% | 93.9% | 85.5% | 79.5% | 88.5% |

The final person-minus-model gap was **10.5 points [2.8, 19.1]** on Muse-B and **5.4 points [−0.8, 12.1]** on DALL·E 3. Intervals resample the eight families as clusters. Using only the presence part of the key, the direct Qwen menu reached 99.5% agreement on DALL·E 3, and people reached 99.8%. The broader acceptance condition offers very little discrimination. Individual historical votes come from a trained panel, and first-attempt speed, skips and clarity on the shortened wording remain unmeasured. The people and models have different experiences of the display. Codex saw sheets of seven or eight images from a single family with the menu shared at top, and Qwen saw one image per query at 384 pixels. Two or more earlier labels are required per candidate image to construct a key. The cost of those labels precedes any tap by a website visitor.

## Does a small batch of actual choices teach anything?

We trained a **single cutoff** on Qwen’s numerical count to predict where the panel switches from “few” to “many.” For each held-out context, use 32 randomly sampled Imagen-D pictures from the other contexts. Train on one archived human or model menu choice per image. The outcome is agreement with a new individual on the held-out generator. We partition the workers so the nine eligible training workers and the remaining evaluators are disjoint, drawing a new partition and sample 100 times. We only keep partitions where each test item has an eligible evaluator. Each context receives equal weight in the estimate.

| Training labels for the cutoff | Muse-B | DALL·E 3 |
| --- | ---: | ---: |
| 32 Codex judgments | 70.93% | 74.84% |
| 32 Qwen judgments | 73.42% | 77.03% |
| 32 generator requests | 71.65% | 78.67% |
| 8 human judgments | 75.27% | 81.25% |
| 32 human judgments | 77.43% | 82.74% |
| Fixed rule treating the counter’s 9+ output as “many” | 80.24% | 84.44% |

Human minus Codex **teaching labels** was +6.50 points [2.45, 11.06] on Muse-B and +7.90 [1.95, 14.81] on DALL·E 3. Actual judgments teach the classifier a threshold near 7.2 in the *model’s reported counts*, and Codex labels a threshold near 5.3. Our last row is an exploratory check added after inspecting the initial cutoff results. It suggests that the gain can be reproduced by a simple rule. The numbers concern one model’s count estimates and a small set of contexts. A universal human definition of “few” would require a broader population and independent quantities.

To test an immediate lab decision we offered a selector five renderings of a prompt, had one person review its top candidate and switched to its second if the review mismatched the desired quantity. We scored the selection using other reviewers, excluding the reviewer from the selected and backup images. For the threshold model’s score, intended-quantity agreement changed **57.9% → 55.8%** on Muse-B and **75.8% → 78.2%** on DALL·E 3. The latter gain had a wide 95% interval [−2.7, +10.2]. This is a small test with 23 and 24 complete prompts respectively. We are testing a more powerful specialist and larger trained selectors.

## Reproduction

Run `python3 -B quick.py quick.npz`, `python3 -B thresholds.py quick.npz` and `python3 -B review.py quick.npz` with NumPy. The snapshot includes source IDs, human menu responses and opaque worker numbers from the original release, a blinded Codex choice and Qwen probabilities from the menu, count and yes/no questions. The reader sees no answer keys. For the two-person key table a human-calibrated threshold was fitted to all Imagen-D items, including the same contexts. It is seven, meaning that the Qwen counter’s estimates from one through seven are labeled “few.” The second table holds out the context from fitting. Results from fits depend on the underlying count model. Independent source downloads, exact menu recovery and model execution are in the broader study directory under `/private/tmp/lab-first/amount/`. [Official dataset and licensing](https://github.com/google-deepmind/geckonum_benchmark_t2i)
