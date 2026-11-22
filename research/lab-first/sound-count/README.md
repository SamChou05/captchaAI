# Can a quick listening judgment help a sound generator?

**Event order has a demonstrated training use. The value of a three-second visitor judgment remains open.** On real generated audio, one listener's judgment improved our estimate of how other listeners would score the same clip. The improvement in choosing which take to deliver was small and uncertain. In a separate subsecond counting study, Qwen3-Omni struggled with a task an energy detector solved exactly.

## What labs actually used

- **Tsinghua University and Huawei, BATON (IJCAI 2024).** People heard a 10-second TANGO generation and saw its three-event caption. They marked whether the sequence matched, with a skip option. Of 1,332 temporal examples, 37.8% matched, 59.4% failed, and 2.8% were skipped. The authors trained a reward model and fine-tuned TANGO using human and learned feedback. In their 40-person evaluation, temporal-prompt faithfulness increased from **3.83 to 4.41 out of 5**. Their CLAP ablation gave 35.9% at baseline, 37.5% with the extra data and no feedback weighting, and 41.9% with feedback. That ablation's endpoint was text–audio similarity. The public human-annotation file contains 1,059 unique clips under 216 captions, one binary value per clip and no listener identifiers. The release supports training, with limited scope for checking agreement between individuals. [Paper, Tables 3–6](https://ijcai.org/proceedings/2024/0502.pdf) · [Released labels](https://github.com/Hannieliao/Baton/blob/main/data/HA/3label_HA.json)
- **National Taiwan University and Amazon (2026).** Three people checked 150 generated clips. They labeled event presence and supplied the order when all events were present. The authors reported **95% human–human exact agreement** on order and **93.5% model–human agreement** on order. They used Qwen2.5-Omni feedback to train TangoFlux. This is a strong automatic comparator for clear sequences. The event-presence requirement matters when a generation omits a sound. [Paper, §§4.5–5.2](https://arxiv.org/html/2607.13408v1)
- **AudioX (ICLR 2026)** evaluated 500 prompts requesting one to five repetitions of a single sound. Gemini 2.5 Pro annotated the generated waveform blind to the instruction. The separate human questionnaire asked for quality and relevance. I found no released panel of individual blind counts on these outputs. [Evaluation protocol, Appendix A](https://arxiv.org/html/2503.10522) · [T2A-bench release](https://github.com/ZeyueT/T2A-bench)

## Generated event order on identical clips

The University of Tokyo's RELATE study collected 0–10 event-order ratings with the description visible. Each person rated event inclusion as well. A separate panel rated overall relevance. The authors trained their predictor on overall relevance. Our experiment uses the individual order ratings to simulate one bit of feedback on a single take. A score of 8–10 means the listener judged most or all events correctly ordered. The threshold approximates a yes/no response. Asking which of two sounds came first while hiding the requested order would change the task. [Paper](https://arxiv.org/html/2506.23582v1) · [Data and instructions](https://github.com/sarulab-speech/RELATE/tree/05935d968f7c4029b8a235b82425c4d2919faf69)

I selected **98 prompts** by reading descriptions before scoring models or comparing outcomes. They describe benign non-speech sound transitions and have at least two screened listeners judging both generated takes. Examples include “A tolling signal bell, then a vehicle honking” and “Birds chirping and tweeting followed by light wood tapping.” Some prompts include extra events or background sounds. The fixed manifest gives the complete convenience sample, the original filenames, SHA-256 hashes, and the two approximate AudioSet classes I assigned from text alone. There are **196 distinct waveforms, 628 order ratings, 289 distinct listeners**, and two fixed generator pairings, AudioLDM vs Tango2 and AudioLDM2 vs Tango. All clips last **10.00 or 10.242 seconds**. We kept the full clips to match the listeners' exposure. Shorter durations and response times are outside this dataset's coverage. [Manifest](clips.csv)

We screen using each listener's mean inclusion score on deliberately mismatched anchors, below 2 for training and below 1 for testing. This reproduces the paper's 7,641/5,865 screened inclusion ratings across the full release. Selecting explicitly temporal captions allows us to keep genuine zero scores. The primary split follows AudioCaps train and test. We remove the six shared test listeners from training, retaining 55 of 58 training prompts with two or more raters for the same-clip comparison. Test has **40 prompts, 80 clips, 126 listeners and 256 order ratings**. Exact captions and waveforms are disjoint. Similar event types and paraphrases can recur. The 36 test prompts with both overall relevance means support a secondary cross-panel check. [Scoring script](analyze.py)

### Would one rating change the choice of take?

For each test prompt, we reveal the thresholded rating of one uniformly chosen listener on one randomly chosen take. We score the chosen take on the mean 0–10 order rating of **all other listeners**, excluding that person from both alternatives. We enumerate every listener and both choices of rated take, average ties, then weight prompts equally. The target is perceived sequence fidelity. The requested order alone supplies no outcome label. We fit standardized ridge regression (penalty 10, one unit of training weight per prompt) on rating differences. A second fit predicts the chance of an independent listener scoring the rated clip at least 8. Brier loss is the squared probability error for this binary response. Intervals are paired percentile bootstraps of 40 test prompts, 10,000 draws, conditional on observed panels and fitted training sets. Repeated listeners and related captions can contribute dependence across prompts.

| Test method | Mean order rating of selected take ↑ | Brier loss ↓ |
|---|---:|---:|
| Random take | 6.191 | |
| Qwen3-Omni, direct | 6.981 | 0.26347 |
| Generator identity, calibrated | 7.055 | 0.23898 |
| EfficientAT, calibrated | 7.096 | |
| Qwen + generator identity, calibrated | 7.192 | 0.23321 |
| Same + one human bit | 7.217 | 0.22393 |
| Qwen + generator identity + EfficientAT, calibrated | 7.192 | 0.23678 |
| Same + one human bit | 7.163 | 0.22741 |

Adding the bit to the full selector changed the delivered score by **−0.029 [−0.200, +0.148]**. The simpler selector changed by **+0.025 [−0.071, +0.169]**. The full predictor's Brier loss fell by **0.00937 [0.00041, 0.02004]**. The simpler predictor's loss fell by **0.00929 [−0.00030, 0.02062]**. On the 36 prompts with separate relevance ratings, the full selector's relevance gain was +0.087 [0.000, 0.251]. One person's thresholded order rating agreed with another's **64.5%** of the time. Feedback about event inclusion gave similar probability estimates, leaving the specific contribution of order unresolved. The script also tests exact-10, the full 0–10 rating and two ratings, and reverses the splits as an exploratory check. [All outcomes](results.json)

Qwen3-Omni 30B A3B Instruct, local 4-bit MLX, received the full waveform at 16 kHz and the same caption as the listeners. We used five response anchors corresponding to 0, 2, 5, 8 and 10. Digit probabilities give expected score and probability of a high rating. Mean probability mass on valid digits was 99.88%. EfficientAT MN10, trained for AudioSet tagging, scored nine evenly spaced, overlapping two-second windows covering the identical audio. We used peak presence, minimum peak, best ordered logit sum, forward-minus-reverse contrast and separation of peaks. The raw ordered score selected takes averaging 5.778. Calibration on training prompts raised this to 7.096. Some class mappings are approximations for complex events. All methods with calibration use prior human training ratings. [Qwen weights](https://huggingface.co/mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit/tree/93b3cbddd65ed4babff8f22fba491cdba7a21778) · [EfficientAT](https://github.com/fschmid56/EfficientAT/tree/a425fdce92572e602a1d5634799bd9f1f2efa806)

### Would a small batch teach a selector for future prompts?

Here **every test decision is automatic**. We select 16 or 64 distinct training clips and draw one eligible rating per clip. Ridge predicts the high-rating bit from generator identity and Qwen's expected score. Matched controls use the same clips and either shuffle human labels within generator or use Qwen's own high-rating probabilities as soft labels. We average 200 training draws, evaluate all listeners on the 40 test prompts, and bootstrap prompts after averaging over draws. With **64 labels**, the selected take averaged **7.128/10**, against **6.994** for shuffled labels and **7.033** for Qwen soft labels. Gains were **+0.134 [0.012, 0.283]** and **+0.095 [−0.463, 0.736]**, respectively. At 16 labels, human supervision scored **6.883** against **7.121** for Qwen soft labels. Human labels carry clip-specific information. The comparison with automatic supervision remains inconclusive. These are cross-generator choices within fixed pairings. Transfer to multiple takes of the same generator remains open. [Transfer experiment](transfer.py) · [Results](transfer.json)

## Subsecond counting with a physical answer

Rohe, Ehlis and Noppeney collected exact 1–4 button responses. We use all **3,680 auditory-only trials** from 23 adults, with 40 repetitions per count per person. The tone was 2 kHz, 27 ms, with 10 ms rise/fall ramps, repeated at 66.7 ms onset spacing. The longest sequence lasted 227 ms. There were 56 practice trials and the auditory-only block could follow earlier audiovisual blocks. The authors released the counts and response times. We reconstructed the four conditions from their specification at 16 kHz, including silence to 750 ms. Both automated methods received the identical reconstruction. Playback hardware, acoustic level and exact original samples are unverified. [Paper and methods](https://www.nature.com/articles/s41467-019-09664-2) · [Behavioral archive](https://gin.g-node.org/TimRohe/TemporalDynamicsMultisensoryCausalInference)

| Beeps presented | Correct human responses, including misses in denominator | Qwen answer | Onset detector answer |
|---|---:|---:|---:|
| 1 | 890/920 (96.7%) | 1 | 1 |
| 2 | 693/920 (75.3%) | 1 | 2 |
| 3 | 627/920 (68.2%) | 1 | 3 |
| 4 | 528/920 (57.4%) | 1 | 4 |

Overall **2,738/3,680 = 74.4% [69.5%, 79.2%]**, bootstrapping people, including 67 missing responses as errors. On the first auditory-only trial **13/23** responded correctly. Across the first presentation of each count per person, **66/92** were correct. Median recorded onset-to-response time among valid answers was **1.017 s**. The paper describes a response screen at 750 ms, and the file contains **726 valid responses earlier than 750 ms**. We report the raw field using its documented units and treat interface timing as uncertain. The detector counts upward crossings of 10% of peak energy after 5 ms smoothing. Padding the fast sequences to 1.5 seconds preserved Qwen's answers. At 300 ms spacing its answers were 1, 1, 3, 3. The detector was perfect in all conditions. Four reconstructed stimuli carry the entire model comparison. People were most accurate on the one-beep condition that Qwen also solved. [Full confusion matrix, timing and controls](beep-results.json)

## Decision

Keep event order as a candidate for a lab's **perceptual evaluation**. A decisive short study would need several actual generations of the same two-sound prompt and generator, each under three seconds. Hide the desired order, ask which sound came first, and include a missing or indistinct option. A second independent listener panel can score the chosen take. Compare selection with Qwen plus an event detector and record first-attempt time and agreement. The released evidence leaves this exact short protocol untested. Clean pulse counting offers little incremental value over onsets. Neither study measures automated abuse, visitor enjoyment, or purchasing demand.

## Reproduction

From this directory, copy the inputs to a scratch folder. The default fetch obtains approximately 10 MB of public human records. The archive here contains model scores and clip identifiers. Audio and participant records stay in scratch. Python 3.12 with NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, requests and remotezip 0.12.6 was used.

```sh
src="$PWD"
scratch=$(mktemp -d)
cp clips.csv tags.csv clips-qwen.jsonl beeps-qwen.jsonl "$scratch/"
cd "$scratch"
python -B "$src/fetch.py"
python -B "$src/analyze.py" > results.json
PYTHONPATH="$src" python -B "$src/transfer.py" > transfer.json
python -B "$src/beeps.py" generate
python -B "$src/beeps.py" analyze > beep-results.json
cmp results.json "$src/results.json"
cmp transfer.json "$src/transfer.json"
cmp beep-results.json "$src/beep-results.json"
```

To recompute the automatic scores, use a fresh scratch folder with only `clips.csv`, set `QWEN` to the local checkpoint directory and `EFFICIENTAT` to the source directory at the linked revision. Place the [MN10 checkpoint](https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mAP_471.pt) at `weights.pt` in scratch. Its SHA-256 is `0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e`. We used torch 2.15.0, torchaudio 2.11.1, torchvision 0.29.2, mlx-vlm 0.7.12, mlx 0.32.4 and transformers 5.23.0 on Apple silicon. Audio retrieval reads selected ZIP members by HTTP ranges and checks their hashes. The 196 extracted files occupy 76 MB. The Omni script resumes by clip ID, so start with fresh output files when changing model or prompt.

```sh
python -B "$src/fetch.py" --audio
python -B "$src/tag.py" "$EFFICIENTAT"
python -B "$src/beeps.py" generate
export PYTHONPATH="$src/../speech/emphasis-generalist"
HF_HUB_OFFLINE=1 python -B "$src/omni.py" "$QWEN"
HF_HUB_OFFLINE=1 python -B "$src/omni.py" "$QWEN" beeps
```
