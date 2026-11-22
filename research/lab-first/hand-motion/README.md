# Can one tap teach a model when a hand lets go?

**Release timing is worth testing with fresh viewers.** Researchers have already used carefully authored hand–object questions to train video models. A separate study tested two naïve people on ten-frame interactions. On those source videos, we found that the location of an event within a clip is learnable. The gain from human labels over a strong automatic teacher was uncertain. Our short task would ask **“When did the hand let go?”** with “first half,” “second half,” and “unclear” as choices. The two-way scores below use bins derived from original frame annotations. Actual visitor responses and their timing remain to be measured.

## What HanDyVQA measured

AIST and the University of Tokyo used five-second Ego4D clips centered on a narration. A language model drafted questions. Agency annotators checked the video, edited or rejected questions, wrote the correct answers, and reviewed machine-proposed distractors. A separate company supplied three professional evaluators who each passed a screen of more than 70% on 30 validation questions. Each independently selected answers. Their macro accuracies were **97.7%, 96.5% and 95.7%**. The paper reports **96.6%** on average and **90.3%** three-way agreement, averaging the five single-answer categories. Gemini 2.5 Pro scored **72.6%** with 16 frames over five seconds. The authors report no per-question response times or first-trial results. The released JSONL contains the edited answers and masks. Individual evaluator responses and model predictions are absent. The authors report paying agencies ¥3,180,000 for question and mask creation and ¥4,510,585 for independent evaluation. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/html/Tateno_HanDyVQA_A_Video_QA_Benchmark_for_Fine-Grained_Hand-Object_Interaction_Dynamics_CVPR_2026_paper.html) · [Full paper and appendix, Tables 3 and 25](https://arxiv.org/html/2512.00885v2) · [Dataset](https://huggingface.co/datasets/aist-cvrt/HanDyVQA/tree/30d7f45cbcd14cfbd28862e50e865a5b8f878d98)

| Question category | Professional accuracy | Gemini | Median words across menu | Exact left/right contrasts |
|---|---:|---:|---:|---:|
| Action | 98.6% | 79.1% | 91 | 5 |
| Process | 95.9% | 73.3% | 99 | 5 |
| Location | 96.6% | 67.6% | 60 | 274 |
| State | 95.3% | 73.9% | 63 | 42 |
| Part | 96.9% | 69.3% | 42 | 20 |

The first two columns are published results on five-choice menus. Objects permits multiple answers and uses average precision. The last two columns are our audit of the released test menus. In **346 questions**, replacing the sole word “left” or “right” in the correct answer produces a distractor verbatim, ignoring case. Examples include which hand received a coin (`location_0044`), which faucet lever turned (`parts_1051`) and which hand flipped the music book (`action_0184`). Selecting just these two choices would change the difficulty. A text-only rule picking the option with the largest average word-set overlap with the other options scored **37.7% macro**, including **49.1%** for State and **43.9%** for Location, against 20% uniform chance. [Menu audit](handy.json)

**Demonstrated use of edited keys.** The release has 1,116 train, 545 validation and 9,431 test questions. Training Qwen2.5-VL-7B adapters by category raised macro accuracy **52.5% → 60.2%** in Table 32, with the largest gain on location **45.5% → 64.8%**. Training an RGB head on frozen InternVideo2 raised **33.3% → 51.0%**. Machine-estimated hand pose and object features raised it to **53.9%**. These experiments use the curated training split. The independent evaluators' taps supply a human comparison. The marginal gain from replacing model-generated answers with human taps and effects on robot policies remain unmeasured. The paper splits by short clips. We found 736 original Ego4D videos shared across training and test, with 3,897 test questions from shared sources and 165 test windows overlapping a training window in time, using the published ±2.5 s extraction rule. [Tables 6 and 32](https://arxiv.org/html/2512.00885v2) · [Extraction code](https://huggingface.co/datasets/aist-cvrt/HanDyVQA/blob/main/tools/extract_video_from_ego4d.py)

**Public demo check.** The full footage requires Ego4D credentials. The authors publish six demonstrations with the question, options and answer burned into the lower panel. We extracted the upper video viewport, restricted it to five seconds to omit mask illustrations, and matched the five single-choice questions by their wording. Four filenames use superseded IDs. On these selected examples, local Qwen3.5-9B scored **4/5** with 16 frames, **3/5** with the middle eight frames spanning about 2.3 s, and **2/5** with one central frame. It recognized a right-to-left wipe with both sequences and missed it with one frame. It required the full sequence for the location of serveware in a refrigerator. The five examples have no public individual human readouts. [Project media](https://masatate.github.io/HanDyVQA-project-page/) · [Ego4D access](https://ego4d-data.org/docs/start-here/) · [Scores](handy.json)

## A ten-frame interaction with published naïve observers

Weizmann's Contact-Release Interaction Dataset (CRID) used 250 consenting crowdworkers to mark the event type, agent, frame and pixel on Something-Something V2 videos. The released file contains 24,222 events on 10,130 source videos, typically with one annotation per event. Three raters on a subset had frame ICC 0.95, measuring relative timing across videos. The experiment used 99 event windows from 33 source videos, plus non-event controls. Two naïve people scored **43.0% exact** and **81.36% within one frame**, and **70.26%** on non-event controls. In Table 2's zero-shot condition GPT-5.2 scored **9.60% exact / 35.35% within one**, and Gemini 3 Pro **8.08% / 30.81%**. Ten consecutive frames at 12 fps span **0.83 s** of playback. The paper gives no response-time distribution. A comparison of frame numbers after viewing a sequence has different demands from a tap during playback. [Paper, §§3–5 and Table S7](https://arxiv.org/html/2511.20162v2) · [Original annotations](https://github.com/hararid/ssv2-contact-release-interaction-dataset/tree/3a8444a50aa7a563459a6038054334814cb3f3f1)

**Reconstruction.** We retrieved all 33 original videos and the listed windows. In video 1979, the listed frames 39 and 55 precede the starts at 40 and 60. We exclude those two before scoring. The test has **97 windows**, 54 releases and 43 contacts, in 15 activity templates. The target is Table S7's event frame minus its start, indexed from zero. Of the 97, **85** have exactly one annotation of the same event type inside the window in the public crowd file. **62** match the listed frame exactly and **82** are within one frame. The exact matches include **60 hand–object** and two object–object events. Table S7 and the crowd file share provenance. Agreement between them measures key consistency. The individual naïve observers' responses are unreleased, so the published human score applies to the original experiment. A paired person-by-item gap and human early/late accuracy remain unknown. [Manifest](manifest.csv) · [Original table](https://arxiv.org/html/2511.20162v2)

### Which methods find the frame?

| Method on 97 reconstructed windows | Exact frame | Within one frame | Correct half |
|---|---:|---:|---:|
| Always frame 4 | 16.5% | 54.6% | 50.5% |
| Qwen, ten-way | 7.2% | 26.8% | 58.8% |
| Largest flow change | 7.2% | 32.0% | 46.4% |
| Qwen per-frame contact change | 9.3% | 34.0% | 56.7% |
| Codex visual reader | 24.7% | 56.7% | 67.0% |

Directly asking Qwen which half scored 48.5%. Using its single-image contact prediction at frame 4 scored 58.8%. On the 60 clips where the public hand annotation exactly matches Table S7, the Codex reader scored 55.0% within one frame.

The simple middle guess matters. Table S7 places all 97 retained events in frames 1–8, and 53 in frames 3–5. We also score early/late, splitting the ten indices at frame 5. The primary task provides the event type to every method and guarantees its presence. Some clips show static, occluded or competing interactions. The results concern temporal localization within these windows. Event discovery in unsegmented video would require a separate test.

Qwen3.5-9B (local 4-bit) saw all ten consecutive frames as separate images, bounded at 256×192 pixels, in order, with the requested event type. We scored the ten possible digit tokens under an exact-frame prompt and separately prompted for early/late. A task-specific alternative asked the same model if a hand touched an object in each individual frame and detected the largest signed change in probability. A second alternative used Farnebäck optical flow at 128×96 with median camera motion removed. We detected the largest change in the flow field and extracted relative early/late movement, coherence, spatial variation and image differences for training. [Qwen model](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [Inference](qwen.py) · [Motion](motion.py)

The Codex read used all ten frames in numbered strips at up to 150×105 pixels, five strips per sheet, shuffled with opaque IDs. I selected one frame per strip, recording the test responses before scoring them. I had already read the paper and some table entries in this context. The displayed strips omitted source IDs and labels. The training strips were read later, after I knew the aggregate test results. This exploratory comparison has a single reader and an unrecorded exact model version. The automated scores correct a decoder issue in the last pixel column of odd-width videos. The original visual strips used the uncorrected edge. We reran all 139 affected windows after replacing the last column by its left neighbor. This changed Qwen’s ten-way choice in 28 of 205 windows and its direct binary choice in two. The uncorrected 64-label student scored 68.1% against 67.0% with Codex labels. We report the reproducible, corrected numbers below. [Reader responses](reader.csv) · [Panel renderer](panels.py)

### Does timing supervision transfer?

The training pool contains **108 other source videos** from a bounded 256 MiB prefix of the original SSv2 archive, restricted to everyday interactions. We randomly selected one hand–object contact or release per eligible source and a valid start with the event in positions 1–8 and no other annotated hand event of the same type. Selection used the annotations, so this experiment assumes an event-containing window is supplied. Training and test are disjoint by video ID and hash, with ten shared templates. Participant, household and object identities are unavailable for disjointness checks. The target for training is the original crowd frame reduced to one bit. We fit a standardized ridge regression with penalty 10 to Qwen scores, state and movement summaries, requested event type and Codex's estimated frame. All teachers use the same randomly sampled 16 or 64 clips and identical features. Controls use within-event-type shuffles, Codex bits, Qwen probabilities or movement-based labels. We average 200 draws, then bootstrap the test source videos 5,000 times for paired 95% intervals conditional on the training pool and test keys. Timing regression, release-only selection and reader recalibration are exploratory follow-ups. [Analysis](evaluate.py) · [Detailed output](results.json)

| Training labels, matched student | 16 labels, all events | 64 labels, all events | 64 labels, release only |
|---|---:|---:|---:|
| Human early/late | 60.6% | 66.3% | 76.7% |
| Human, shuffled within event | 52.9% | 52.4% | 49.9% |
| Peak motion | 52.6% | 48.7% | 55.6% |
| Qwen late probability from ten-way prompt | 59.5% | 57.5% | 59.3% |
| Qwen per-frame state transition | 59.8% | 58.1% | 61.3% |
| Codex early/late | 63.9% | 66.3% | 75.7% |

**All events.** Adding 64 human training labels gave **−0.02 [−4.4, +4.7] percentage points** against the matched Codex teacher and +13.9 [+8.1, +20.3] against shuffling. Relative to using the Codex reader directly, the trained model fixed 10.3 errors and introduced 11.0 on average, a net change of -0.7 [-6.4, +5.7] points. For the finer timing endpoint, a student trained on 64 human frames scored 62.3% within one frame. Training on the early/late labels mapped to bin midpoints scored 62.0%. Simply moving the Codex estimate halfway toward the window center and rounding scored 66.0%.

**Release only.** Restricting to the 65 training releases and 54 test releases from 27 test videos gave a stronger result. Each draw uses 64 of the 65 training cases, so the training draws are highly similar. The human-trained student reached **76.7%** with a matched Codex-teacher difference of **+1.0 [-7.4, +10.1] points**. Using only local Qwen and flow features, the same human supervision reached 74.8%. The direct Codex reader selected the right half in 39/54. A threshold learned on all 65 original training releases moved the start of the late bin from predicted frame 5 to 6 and scored **43/54 (79.6%)**. The shift of one frame is 83 ms. Across 200 draws of 4, 16 and 64 human training bits, threshold calibration scored 72.5%, 75.7% and 79.6%, respectively. At 64 the gain over the unadjusted reader is +7.4 points [−3.8, +19.0]. This simple rule accounts for the observed performance of the larger fitted model. A possible use is teaching a lab’s convention for where release falls between the last visible touch and first visible gap.

**The next discriminating observation** would be a new listener's first answer to a release-only clip. Randomize the release position, include absent and unclear cases, and obtain independent reference frames on new objects. Compare the first tap against the calibrated automatic reader on those same videos. Record total time including replay. The original data establish useful temporal annotations for evaluation and for improving weaker models. Evidence of scalable visitor ease and a gain over a calibrated strong reader remains limited.

## Reproduction

From this directory, `python -B evaluate.py` recomputes the CRID report from the manifest, visual judgments, Qwen outputs and flow features. It needs NumPy and scikit-learn. We used Python 3.12, NumPy 2.5.4 and scikit-learn 1.9.1. The archive contains no video frames. Source media and annotations have the original research terms. [SSv2 / CRID terms](https://github.com/hararid/ssv2-contact-release-interaction-dataset/blob/main/LICENSE.txt) · [Public video mirror](https://huggingface.co/datasets/jxie/something_something_v2/tree/86851581ad645fbce86488d474604ea2021ab3cc)

For inference, work in a fresh scratch folder. `download.py` retrieves the 141 selected source videos by public mirror row and verifies the revision and SHA-256. The source files occupy about 13 MB. Existing files at `videos/<id>.webm` are accepted when their hashes match. The scripts use requests, opencv-python 5.0.0.93, Pillow 13.0.0, mlx-vlm 0.7.12, mlx 0.32.4 and transformers 5.23.0 on Apple silicon. Set `QWEN` to the linked checkpoint directory. Model outputs resume by key, so use a fresh folder for a new prompt or model. Run `panels.py test` or `panels.py train` to render the strips in scratch. The reader's recorded answers join by key.

```sh
src="$PWD"
scratch=$(mktemp -d)
cp manifest.csv reader.csv "$scratch/"
cd "$scratch"
export PYTHONPATH="$src"
python -B "$src/download.py"
python -B "$src/motion.py"
for task in exact binary state
do
    python -B "$src/qwen.py" "$QWEN" "$task"
done
python -B "$src/evaluate.py" > results.json
python -B "$src/handy.py" "$QWEN" > handy.json
```

We independently retrieved and hash-checked all 141 selected sources by mirror row. Recomputed motion features, the full five-demo report and the archived CRID numerical report matched byte-for-byte. All three Qwen tasks reproduced the same score vectors on two repeated clips after the decoder fix. Ruff checks and formatting passed.
