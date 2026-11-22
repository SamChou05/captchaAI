# Does a timestamp help a video model answer a question?

**Human timing improved QA when it identified the event relevant to the question.** On 154 questions, a frozen two-frame reader answered **110 correctly** when the window was chosen using the midpoint of the human-marked evidence, versus **94** after swapping the two questions’ times in each video. A blinded Codex selector also yielded **110**. On new videos, learning to select a window from human-derived labels gained **1.9 points [−3.2, +6.5]** over a matched automatic teacher using known training answers. Published evidence supports training with temporal labels. The incremental benefit of a fresh tap over a strong contemporary selector remains uncertain.

## Where a lab already used the timing

- **UNC Chapel Hill trained an answerer with crowd-marked evidence spans.** Mechanical Turk workers watched a subtitled 60- or 90-second clip, wrote seven questions, marked the start and end of evidence for each, and supplied one correct and four incorrect answers. The bundled task paid $1.30 per clip. On the same QA corpus, adding the temporal supervision term to STAGE raised held-out TVQA+ validation accuracy from **68.31% to 71.40%**. On the larger TVQA test set the gain was **69.67% to 70.23%**. For the complete TVQA+ model, supplying the true interval at inference moved accuracy from **72.56% to 73.28%**. This isolates a use for human timing in training. The historical ablation compares inclusion versus omission of those labels. The current value over a synthetic teacher needs a separate test. [Original collection §2](https://aclanthology.org/D18-1167.pdf), [TVQA+ Tables 4 and 6](https://aclanthology.org/2020.acl-main.730.pdf#page=7)
- **NVIDIA’s MimicGen pipeline uses subtask endpoints to splice robot demonstrations into synthetic trajectories.** On ten cube-stacking demos, the cookbook reports generation success of **41% at reference timing and 14.8% with zero-shot Cosmos Reason 1**. The source leaves the precise provenance of the 41% comparator unspecified. For fine-tuning, NVIDIA extracted timestamps from object trajectories and robot kinematics and manually refined them. Cube-stack timestamp MAE dropped **0.769 → 0.434 s**, while zero-shot Qwen3-VL-235B reached **0.260 s**. The manual correction’s incremental effect on generation success remains unmeasured. [NVIDIA recipe and results](https://nvidia-cosmos.github.io/cosmos-cookbook/recipes/post_training/reason1/temporal_localization/post_training.html)
- **SF-Net tested actual one-frame labels against simulated points.** On THUMOS14, one human-marked frame per action gave **60.2 mAP@hit** for action spotting versus **57.6** when sampling one frame uniformly inside an existing gold interval. Mean segment-localization mAP was **40.6 vs 40.5**. Four trained annotators took **50 seconds per minute of GTEA video** to mark a point per action, compared with 300 seconds for full intervals. This is a timing-label comparison on a localization endpoint. The viewing and search burden matters even if the final input is one click. [SF-Net Table 1 and §4.4](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123490409.pdf#page=10)

The November 2026 EgoBoundary paper evaluates acceptance of proposed generic event boundaries against consensus. Model κ was **0.394** within the human range **0.248–0.534**. The downstream question is whether any disagreements affect the task. CUA-Suite extracts its evaluation screenshots halfway between logged desktop actions to control cursor leakage. This leaves the incremental value of human timing for computer use unresolved. The earlier GUI readiness study concerns timing after a known action. [EgoBoundary Table 3](https://arxiv.org/abs/2611.16452), [CUA-Suite Appendix B.1](https://arxiv.org/abs/2603.24440), [prior GUI study](../../gui-readiness/README.md)

## Two questions, two events in the same video

National University of Singapore hired **30 trained undergraduates**, paid per segment, to annotate the temporal evidence for existing NExT-QA question/answer pairs. Each pair received at least two annotations, then a check and refinement. Annotators used ELAN to mark the interval showing the answer with enough context for the question. They had the full clip and knew the answer. The team released 10,531 segments for 8,911 QA pairs to test grounding. The public annotations are adjudicated spans. Individual taps, rejection rates and per-item annotation times are unavailable. [Paper §3.1](https://openaccess.thecvf.com/content/CVPR2024/papers/Xiao_Can_I_Trust_Your_Answer_Visually_Grounded_Video_Question_Answering_CVPR_2024_paper.pdf), [criteria and payment](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Xiao_Can_I_Trust_CVPR_2024_supplemental.pdf), [original annotations](https://github.com/doc-doc/NExT-GQA/tree/63772e0256ad9e34b83d6a108f1ba2041b924607/datasets/nextgqa)

I used a text filter for animal-related ordinary videos, excluded sensitive terms, and required a video ≥12 s with two questions whose individual evidence spans had disjoint interiors. A fixed hash chose one pair per eligible test video before inference. The subset favors events distinguishable in time. All 77 eligible videos decoded, including seven whose nominal frame count exceeded the decodable count. In those cases I used the actual count. The 154 questions have a median source video duration of 32.9 s and median evidence interval of 4.3 s.

For each video, six candidate windows cover the timeline at equally spaced start times. Each comprises **two still frames taken 2.4 s apart**. The downstream reader sees one pair, the question and its five options, with no selected row index or timing metadata. Accuracy uses the original independently collected QA key. The start rule chooses the tile whose first frame is nearest the annotated onset. The center rule chooses the tile whose midpoint is nearest the annotated interval midpoint. These are projections of rich human intervals to six choices. **A visitor has yet to perform the proposed tap.** Swapping the two human choices inside one video preserves its visual content, overall event distribution and frame budget.

The frozen Qwen3.5-9B selector sees all six pairs and the question/options, and picks one row. An answer-aware version sees the known answer, matching the original annotator’s information on that dimension. A separate Codex vision reading selected rows and answered questions from the same overview after interim aggregate results were available. I saw both questions together, with no item keys, human times or item-level model outputs during the reading. The human annotators saw continuous video. Search exposure and effort differ across methods. The two-frame budget applies to the downstream reader. All Qwen answer calls were independent and blind to selector and gold. [Fixed plan and exploratory amendments](PLAN.md), [pinned model](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

| Evidence supplied to two-frame Qwen reader | QA accuracy | Gold-answer log loss |
|---|---:|---:|
| Human start, nearest window | 68.8% | 0.877 |
| Human midpoint, nearest window | 71.4% | 0.807 |
| Other question’s human midpoint | 61.0% | 1.118 |
| Random candidate, expected | 63.1% | 1.031 |
| Largest pixel change | 59.7% | 1.206 |
| Uniform frames at 25% and 75% | 65.6% | 1.019 |
| Qwen selector | 68.2% | 0.867 |
| Qwen selector given answer | 70.1% | 0.825 |
| Codex selector | 71.4% | 0.820 |
| Exact human start and 2.4 s later | 70.8% | 0.838 |
| Endpoints of full human interval | 73.4% | 0.871 |

The **primary start-based choice** gained +0.6 percentage points [−3.9, +5.8] over Qwen selection and −2.6 [−7.1, +1.9] versus Codex. The midpoint gained **+10.4 pp [3.9, 17.5]** over the swapped midpoint, +5.8 [−0.6, +13.0] over uniform frames, +3.2 [−1.3, +7.8] over Qwen and **0.0 [−4.5, +4.5]** versus Codex. Source midpoint and Codex picked the same tile on 92/154, with six questions uniquely answered correctly using each method’s tile. Source midpoint put 63.6% of supplied frames inside the annotated interval, versus 48.7% for Codex and 33.4% for Qwen. Greater alignment to the source intervals translated into little difference in downstream QA at this sample size. The latency of the interface and the work required to find the event are unmeasured.

For example, question 2637691975_5 asks why a dog stood up. The reader given the relevant pair beginning at 7.7 s selected the correct answer about reaching food. Given the other question’s pair at 0 s, it chose seeking attention. The strong automated comparison matters here too. Direct Codex on the 12-frame overview scored **86.4%**. Using that prediction to select the window whose Qwen answer most favored it scored **77.9%** with six reader calls per question. Qwen alone on the overview scored 64.9%. This tests a specific small-reader bottleneck. The end-to-end cost and reader can change the ranking of methods.

## Could a lab train a better selector with those choices?

I trained identical six-way window selectors in five folds grouped by source video. Each received one target window per training question, totaling 122–124 indices per fold. Labels came from the human start, human midpoint, Qwen with the known answer, or the window maximizing Qwen’s probability of the known answer. All features are available before learning a test answer, including Qwen selection probability, Codex choice and distance, normalized time and its square, pixel change and a positional cue from the question. The held-out reader received two frames. Labels differ in production effort, despite identical counts and training recipe.

| Training target | Held-out QA accuracy |
|---|---:|
| Human start | 69.5% |
| Human midpoint | 72.1% |
| Qwen given the training answer | 68.2% |
| Highest downstream likelihood for the training answer | 70.1% |

The human midpoint gained **+1.9 pp [−3.2, +6.5]** over automatically maximizing gold-answer likelihood and **+0.6 pp [−2.6, +2.6]** over the direct Codex selector, with model refits in each bootstrap. The human start was −0.6 pp [−5.8, +5.8] versus the likelihood teacher. These results concern a learned combination of existing selectors and timing cues. They are exploratory, with limited power for small improvements.

For a prospective study, show six pairs with a concrete question and ask which pair best shows the answer, with an option for insufficient evidence. Record the selected tile, exact time range and response duration. Compare one new person with Codex on the identical overview, with equal access to the question and options. Evaluate the chosen two frames using an independent reader on held-out videos. If the goal is to train a selector, compare against automatically choosing the window that maximizes a known training answer’s likelihood. Success requires better QA on new prompts at the same downstream frame budget. Participant speed and accuracy for this interface remain open.

## Reproduction

Run `python analyze.py 500` here with Python 3.12, NumPy and SciPy for the archived numerical analysis. Inputs are compressed per-question numeric measurements, including original video/question IDs, spans, answer index, lexical-time cue and model probabilities, plus the frozen Codex choices. Images and raw video stay in scratch. Point estimates use all questions, and paired percentile intervals resample whole videos 5,000 times. The training analysis also refits selectors on 500 video bootstrap samples, keeping copies in their original folds. See [results](results.json). Intervals are exploratory and condition on the benchmark cohort and readers. Pretraining overlap is unknown.

To rerun inference copy the scripts and codex.csv into an empty scratch directory. Use Apple Silicon with mlx-vlm 0.7.12, transformers 5.23.0, OpenCV, Pillow, NumPy and SciPy. Obtain the pinned weights above. The download script fetches the original author CSV and interval JSON and verifies each selected MP4 against its SHA-256 in the pinned public mirror. Full inputs and scores are in `/private/tmp/lab-first/event-boundaries/downstream`. Video rights follow the original sources. [Video mirror and terms](https://huggingface.co/datasets/shuzhig/nextgqa/tree/3fc4ace54d7566f46145ec29138e912e557ae870)

```sh
export PYTHONPATH=.
python download.py
python qwen.py /path/to/weights
python packet.py   # Rebuild the overview sheets and questions, if desired
python analyze.py 500
```
