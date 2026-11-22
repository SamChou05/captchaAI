# Tap the picture the clue describes

**Verdict.** Cornell demonstrated a way to improve a model’s descriptions through interaction with people. A reader’s first choice measures whether the model communicated its intended meaning. On the latest system, 754 of 767 human mistakes occurred on screens where Cornell’s own listener model assigned a majority of its probability to the intended answer. A real user can expose a failure even when the model understands its own wording. The same specialist makes the original task exceptionally weak for verification. We found little evidence that a small additional batch of taps improves selection of clear clues beyond a lab’s existing tools. [Paper](https://aclanthology.org/2024.emnlp-main.721/) · [Released interactions](https://huggingface.co/datasets/lil-lab/cogen/tree/f51e7997e44d5bcf13b69153ba8b11f3e2717c16)

## What the lab did

The speaker model sees ten silhouettes and the intended target. It writes a clue. A human listener sees the ten silhouettes in a different order and clicks one. The intended target makes success checkable. The study also reversed the roles so humans wrote clues. The team trained IDEFICS2-8B on both roles, used successes and failures as feedback, shared examples between tasks and reranked ten generated clues with its listener model. A tap with a success bit is genuine feedback for training the speaker. The complete experiment also benefited from human-authored examples, initialization on 104 successful human–human examples, validation and joint inference. Its gain from taps alone is unresolved. Even the ablation without data sharing uses shared parameters. [Paper, §§3–5 and Appendix A](https://aclanthology.org/2024.emnlp-main.721.pdf)

We recovered 43,492 interactions with a human listener and model speaker across four rounds and all systems. On the full system, human success climbed from **1,040/2,000 (52.0%)** to **2,730/3,497 (78.1%)**. The starting model brought back at the end scored **1,909/3,499 (54.6%)** with the same pool of experienced players. This provides evidence for improved communication after training. Each model got distinct trials. The study retained 41 screened workers with prior training and practice. In the last round 34 played listener for the full system. On the 57 sessions starting with this system in the speaker role, 26 workers got **44/57** right on the opening trial. Median logged time was six seconds, with three values outside the nominal 0–15 second range. The first clue per display had **792/1,048 (75.6%)** success, seven seconds median. The retained records give one selection per round. They omit a reliable denominator for skips and abandonment by first-time visitors. [Recruitment and task protocol, Appendix E](https://aclanthology.org/2024.emnlp-main.721.pdf#page=15)

## Two very different machine comparisons

The released specialist assigns a normalized probability to each candidate given the listener’s own display and the clue. The saved field for model-speaker rounds gives the intended target’s log probability. Probability above one half certifies that the target is the unique top choice. This holds on **3,478/3,497 (99.46%)** final-round screens. Of the remaining 19, humans succeeded on six. At most six of 3,497 screens could have had both a successful human and a failing specialist. The speaker actively used this model family to select its clues. The bound is specific to this generator, familiar shapes and the published protocol. [Saved score computation](https://github.com/lil-lab/cogen/blob/HEAD/continual_learning/cl_save_ips.py#L103-L127) · [Normalization](https://github.com/lil-lab/cogen/blob/HEAD/models/joint_inference.py#L228-L232)

On 128 randomly chosen last-round items, a blinded Codex vision reader scored **85/128** and the archived people scored **97/128**. On 64 early items the scores were 35/64 and 30/64 respectively. A single reader inspected the original descriptions and silhouette arrangements on four-item sheets with option numbers. Its exact checkpoint is undisclosed. It had no access to target keys or human choices. Using the generalist alone would lead to an optimistic conclusion about verification. [Reader study](vision/)

## Does collecting taps improve a decision?

The lab can choose which of two clue-and-display combinations to show for the same target silhouette. The original records offer one human outcome per combination. We could identify zero repeated target-and-display combinations across the 43,492 interactions. Our comparison therefore changes the distractors along with the clue. It tests a selection decision within the game. A test of which wording is best with the display fixed needs fresh people or another dataset.

We fit a ridge predictor of human success using features available before a visitor clicks. These include the speaker’s and listener’s scores, clue length and rarity, and text similarity to model-generated clues for each candidate from rounds one and two. It trains on other target shapes and other listeners within round four. The underlying game model and historical text library have previously encountered the shapes. There are 3,139 eligible pairs across 689 targets and 2,748 distinct screens. Each pair has a different clue and listener for each member. An estimate averages within target, then across targets. [Predictor](evaluate.py) · [Feature extraction](prepare.py)

| How the lab picks a screen | Human success on the selected screen |
| --- | ---: |
| Random | 77.72% |
| Higher specialist confidence | 82.53% |
| Predictor trained on 64 actual taps | 80.36% |
| Predictor trained on 256 actual taps | 81.89% |
| Same predictor trained on 256 specialist probabilities | 82.62% |
| Predictor trained on 1,024 actual taps | 83.14% |
| Same predictor trained on 1,024 specialist probabilities | 83.22% |
| Earlier human outcomes from round three | 83.04% |
| Earlier human outcomes plus 256 new taps | 83.23% |

The 256-tap result differed from direct specialist confidence by **−0.64 percentage points [−1.69, +0.43]**. Adding 256 taps to the historical data yielded **+0.19 points [−0.28, +0.73]**. Taps helped estimate the actual likelihood that someone would understand a clue. Raw confidence had Brier error 0.2088, compared with 0.1657 after fitting on 256 taps, and 0.1679 using historical human outcomes. Improved probability calibration produced little benefit for ranking. We held out one of five target groups and one of two listener groups simultaneously. Both items of a pair have predictions from the same model. Label counts are per fit, averaged over 30 subsamples. Intervals resample targets 5,000 times conditional on fitted models and this worker pool.

For an equal-budget comparison with a contemporary generalist we trained on the same 128 screens judged by the blinded reader, using the human or Codex success bit. We removed all of those targets from evaluation and excluded both test listeners’ responses from each fit. This left 109–128 labels per fit, median 119, and 5,167 test pairs across 683 shapes. Human labels gave **82.38%** success, Codex labels **81.36%** and specialist probability labels **81.90%**. Human minus Codex was **+1.02 points [−0.33, +2.38]**, and human minus specialist labels was **+0.48 [−0.55, +1.56]**. These are different test pairs from the table. Uncertainty conditions on one sampled training packet. [Matched test](matched.py)

## Shortening the task

In the original ten-option round, 520 of 767 mistakes landed on a similar shape from the authors’ three- or four-shape cluster. A four-option version that preserves that cluster plus a random filler when needed would retain an expected 544 mistaken choices. **Under the assumption that a person keeps a previous favorite when it remains visible**, even perfect recovery on every removed mistake gives 84.44% success. This is a counterfactual calculation. A smaller layout could change how people perceive the choices. The four-option pilot needs its own first-attempt measurement of success, skips, clarity, response time and enjoyment. [Audit script](audit.py)

## Reproduction

From this directory, `python3 -B evaluate.py features.npz` reproduces the table using NumPy. For the matched comparison use `python3 -B matched.py features.npz vision/codex.jsonl` with the archived reader outputs. To rebuild from source, install NumPy, SciPy and scikit-learn, then run the following commands.

```sh
python3 -B download.py /tmp/cogen-data
python3 -B audit.py /tmp/cogen-data
python3 -B prepare.py /tmp/cogen-data features.npz
```

The download script checks the hashes of all six source files. The row join checks the target, description, response, display, listener and reward against the processed release. A second extraction reproduced every feature and both passes of the primary analysis returned identical JSON. The released data contain no independent panel for each exact display. Future tests should use independent readers on the same alternatives and a second model to generate fresh descriptions.
