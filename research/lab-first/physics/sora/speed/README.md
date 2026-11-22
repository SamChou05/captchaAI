# Does a speed judgment help a video lab?

**A single “slow / normal / fast” tap adds some information about how other viewers perceive the same clip.** The observed benefit is small for choosing which videos to keep. A model trained on 128 such taps showed little advantage on new clips over matched machine judgments. A check based on four of five previous voters agreeing would reject about 45% of held-out responses.

## Which lab decision the tap informs

Rapidata asked “How does time pass in this video?” on early Sora outputs. Our sample uses **3,420 actual responses** on the same 180 five-second videos as the [physics-rating study](../README.md). People chose slow, normal or fast. A reviewer supplied an answer about the clip as rendered. A model reader found explicit requests for playback speed in just 2/180 prompts. The original votes, source labels and videos let us evaluate finding footage at a desired pace. Choosing a corrective playback multiplier requires a separate experiment showing people retimed versions. [Original speed dataset](https://huggingface.co/datasets/Rapidata/sora-video-generation-time-flow/tree/616009b99b8203aa21c80d54b0976aed8db3bc0d)

In *Seeing Fast and Slow*, eight annotators labeled 2,400 clips for slow motion, including an unknown option, with titles and descriptions available. The team used determinate labels to train and evaluate a classifier for curating footage. The same paper reports a separate slider experiment measuring natural playback speed. *Pulse of Motion* used 1,490 human comparisons of generated videos to evaluate retiming. Global retiming had 44.2% of normalized Bradley–Terry preference strength, original footage 19.0%, and local retiming 36.9%. The result validates a decision about retiming. The Sora experiment below measures the value of a categorical judgment at a single playback rate. [Curation protocol](https://arxiv.org/html/2604.21931v1#A2) · [Retiming evaluation](https://arxiv.org/html/2603.14375v1)

## Selecting clips to keep at a requested pace

We trained a selector on other prompts’ historical ratings. It combined blinded Codex and Qwen estimates, optical flow, the VideoMAEv2 speed specialist and a text-only forecast. Each candidate received zero, one or three of its actual archived ratings as extra evidence. We withheld those responses from the evaluation. Each table entry gives the share of **remaining votes** calling the selected clips the requested speed. The selection rates are fixed for each objective.

| Selection within each 36-clip test fold | Automatic | Plus one vote per candidate | Plus three | One-vote gain and 95% interval |
|---|---:|---:|---:|---:|
| Keep 7 most likely slow | 54.8% | 56.7% | 58.6% | +1.9 pp [−1.0, +6.2] |
| Keep 18 most likely normal | 40.9% | 41.0% | 41.6% | +0.05 pp [−0.37, +1.15] |
| Keep 7 most likely fast | 50.4% | 52.1% | 53.7% | +1.7 pp [−0.9, +5.1] |

One vote lowered three-category Brier error for predicting a separate vote from **0.6300 to 0.6253** (improvement 0.0047, interval 0.0032–0.0064). Three votes gave 0.6184. A better-regularized model selected on other prompts gave a similar one-vote reduction (0.0053). Adding the eight automated physics scores or restricting to video features alone leaves the one-vote Brier effect similar. The ranking changes have wider uncertainty. Five votes on the 177 clips with at least six responses improved fast retrieval by 6.2 points (0.2–8.6) in a secondary test across several outcomes. [Primary](immediate.json) · [Five-vote sensitivity](five.json) · [Other controls](sensitivity.json)

**Collection stopped based on the answers.** Rapidata reports stopping at confidence above 0.999 or a target of 30 responses. Actual counts range from 5 to 34. Shorter vote lists disproportionately contain agreement. We omit the response count as a predictive feature. The random-withholding estimate describes the final, adaptively stopped panels. A sensitivity check using only the first listed vote to predict the fourth and fifth, still training on other clips’ full panels, reduces Brier error by 0.0030 (interval −0.0025 to +0.0086). Using five listed votes on each training clip reduces the gain to 0.0005 (−0.0041 to +0.0047). Listing order has no verified timestamps. A fixed-count prospective sample would resolve the uncertainty.

The original raw votes on **overall physics** supply an external outcome on identical clips. When selecting the half with the best predicted overall physics ratings, adding one speed vote to an automated predictor changed the retained mean from 3.0085 to 2.9975/5 (difference −0.011, interval −0.014 to +0.002). [Cross-question test](sensitivity.json)

## Teaching a model to assess new clips

Using 128 training clips with one original speed vote apiece, the primary learner predicted held-out votes with Brier error **0.6931**, compared with **0.6492** using the same clips with averaged Qwen and Codex probabilities as labels. Lower is better. The human-labeled model selected slow/normal/fast footage scoring **47.8%, 38.1%, 44.7%**, respectively. Machine labels gave **53.5%, 40.5%, 41.0%**. The three selection differences have intervals crossing zero. A four-feature learner reduced the Brier difference to 0.0069 [−0.004, +0.017]. Its fast retrieval scored 46.9% with human labels, 41.9% with machine labels and 46.8% with a direct uncalibrated speed specialist. The source supplies individual categorical human decisions and machine probability vectors. The generative model stays frozen. [Training comparisons](learned.json)

## Can the same item verify a visitor?

Two randomly chosen responses agreed on speed **42.7%** of the time, against 33.6% expected from class frequencies. Overall physics judgments collapsed to three groups agreed 37.6%, against 36.4% expected. The questions and collection rules differ. Requiring four of five speed voters to agree on a key retains **31.4%** of the original clips in expectation, with at least one spare vote. A remaining response matches **55.2%** of the time. A calibrated model using video features matches **61.1%**. The source lacks stable rater IDs, first-visit response times and skip records. The one-second condition measures model behavior only. [Key analysis](check/) · [Video models and durations](controls/README.md)

## Reproduce

Use Python 3.10+ and NumPy from this directory. The parent study records source IDs, folds, the excluded files and the numeric physics snapshot. We verified all four reports from the archived snapshots. [Speed model](https://github.com/Seeing-Fast-and-Slow/Seeing-Fast-and-Slow)

```sh
python3 pace.py dataset.npz 1500
python3 pace.py dataset.npz 1500 5
python3 learn.py dataset.npz 1500
python3 sensitivity.py 1500
```

For reconstruction, pass the pinned speed Parquet to `labels.py` (requires PyArrow), then `python3 build.py controls PATH_TO_SPECIALIST_SORA_JSONL`. The original order of the first five votes is in `labels.npz`. Our 128 draws withhold three votes from each clip so the 0/1/3 comparisons share the exact evaluation votes. Historical ridge calibration uses exact moments for disjoint draws from the per-clip histogram. Training the other-prompt learner uses one vote per training clip, using all votes on held-out clips for evaluation. The main ridge fit uses penalty ten on standardized features and an unpenalized intercept. The 1,500 prompt-cluster resamples hold fits fixed and reselect each fold's top fraction including fractional ties. We verified the closed-form vote fit and resampling against direct enumeration and checked held-out label independence. Source clips are all from one early generator and 179 distinct prompts. The decision spans different scenes, with a single repeated prompt kept in one fold.
