# Can a few listener judgments teach an audio model to hear emphasis?

**Yes for predicting perceived emphasis. For choosing which recording to deliver, automatic labels worked as well.** On eight E‑VOC sentences, we trained a small classifier on frozen Gemma audio representations. With 96 human responses per fit, it picked the same word as a held-out listener 25.82% of the time, up from 15.70% for Gemma's prompted answer. An identical classifier trained on 96 labels from a blend of three specialists reached 25.69%. Using the specialists directly reached 38.58%. All human evidence comes from the original listening study. [E‑VOC paper](https://arxiv.org/html/2509.13989v1) · [Data and license](https://huggingface.co/datasets/wizzzzzzzzz/E-VOC)

| Method | Match a listener's word ↑ | Requested-word Brier ↓ | Listener hears request after choosing best of three ↑ |
|---|---:|---:|---:|
| Gemma 4 12B IT, prompted | 15.70% | 0.15917 | 16.60% |
| Qwen3-Omni 30B A3B, prompted | 21.72% | 0.16134 | 19.54% |
| Word classifier, 96 requested words as labels | 12.75% | 0.12927 | 15.77% |
| Word classifier, 96 soft EmphaClass labels | 24.35% | 0.12089 | 20.02% |
| Word classifier, 96 soft labels from three specialists | 25.69% | 0.12269 | 20.11% |
| Word classifier, 96 listener votes | 25.82% | 0.11963 | 19.96% |
| Classifier on Gemma's answer position, 96 listener votes | 16.75% | 0.12781 | 15.06% |
| Linear calibration of two specialists and duration, 96 votes | 37.66% | 0.09975 | 22.04% |
| Fixed blend of three specialists | 38.58% | 0.09716 | 22.66% |

The requested-word Brier score measures the mean squared error of a probability forecast for a binary event. Would a listener choose the word that the generator was asked to emphasize? With 96 votes, the classifier reduced this error by **0.00125 [0.00017, 0.00266]** against its strongest matched automatic training source, soft EmphaClass probabilities. At 24 votes the improvement was 0.00078 [−0.0001, 0.0016]. For choosing a recording, the 96-vote classifier's difference against training on the three-specialist blend was **−0.15 percentage points [−0.76, +0.45]**. A randomly chosen take achieved 15.11% recognition. Our evidence supports a small change in probability estimates with little effect on selection. The companion studies test short speech and additional responses to an individual clip. [Short recordings](../../emphasis-adobe/README.md) · [Verification and per-clip value](../../emphasis-joint/README.md)

## What the models heard

Each input contained the original waveform resampled to 16 kHz and the supplied six-word sentence. We paraphrased the study's question about the most prominent word and offered the six words in order, “No word emphasized” and “Unclear.” We excluded the filename, requested word, generator identity and all listener labels from the prompt. The file key identifies the row after inference. After a six-clip formatting check, we supplied the fixed response prefix “My choice is option ” and scored digits 1–8 at the next position. Each score record contains the eight conditional probabilities, full-vocabulary log probabilities of the digits, the highest-probability token and audio token count. All 1,440 outputs include both nonlexical choices.

Gemma's full-vocabulary top token was a valid digit in every case and the eight digits carried 99.93% of probability mass on average. With a forced lexical prediction it agreed with listeners **15.70%**, versus **14.88%** when given another recording of the same sentence from the same generator. The paired difference was **+0.82 points [0.05, 1.82]**. This control averages over every other possible recording within those groups. Replacing eight waveforms by silence of the same duration changed five raw choices. [Gemma results](gemma.json) · [Gemma scores](gemma.jsonl.gz) · [Gemma audio architecture](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/)

Qwen3-Omni 30B A3B Instruct was the stronger prompted generalist. It agreed with a listener **21.72%** versus **20.07%** with swapped recordings, a gain of **1.65 points [0.41, 3.22]**. The eight digits carried 99.86% of probability mass on average and all top tokens were valid digits. We used the same prompt, waveform and response prefill for both generalists. We resumed Qwen in several batches using its original uncached forward pass. After reducing audio padding to ten seconds we verified identical probabilities on eight repeated clips. The longest recording lasts 8.54 s. To rerun, download the linked revision and use its directory as `--model` without `--features`. [Qwen results](qwen.json) · [Qwen scores](qwen.jsonl.gz) · [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit/tree/93b3cbddd65ed4babff8f22fba491cdba7a21778)

## Training and evaluation

Use the joint study's 1,434 recordings with a valid requested word. Its counts exclude one anomalous worker, repeated worker–clip pairs and blank responses, leaving four disjoint listener cohorts. We retain the clip with failed automatic alignment and use the aligner's evenly spaced fallback. Each test fold holds out a complete sentence and the entire cohort that rated its test clips. We draw 24 or 96 training clips without replacement and take one random eligible response per clip. Controls receive automatic labels on those same training clips. Each budget is per fitted head. We repeat 12 draws per fold. Every held-out clip contributes equally, and every eligible listener on that clip contributes to its estimated probability of each answer. Nonlexical responses count as misses for lexical predictions. Intervals resample the eight sentences 5,000 times after averaging over training draws, conditional on the fitted models and observed cohorts.

The word classifier uses automatic CTC alignments from the companion study. For each word, we average its audio-token states at decoder layers 4 and 16, normalize each vector to unit length and concatenate with equal weight. A shared ridge regression with penalty 1 and an intercept predicts the binary event that a listener chose that word. We clip estimates to [0, 1] for Brier loss. The alternative classifier uses the final prompt position and fits six outputs. We chose the layers and label budgets before comparing the heads to listener votes. A recent study motivates reading acoustic information from intermediate Gemma layers. The model change here is a trained classification head. A fresh pilot would need to measure first-attempt agreement, response times, skips and uncertainty. [Prior work](https://arxiv.org/html/2611.11573v1) · [All classifier results](probes.json)

We added the selection test and the three-specialist control after observing the first classification results. For selection we group all **474 complete triplets** with identical generator, sentence, prompt template and requested word. Each take was rated by a different cohort. Training excludes **all three** test cohorts and the test sentence. The lab chooses the take with the highest score for the requested word, averaging ties. We then measure recovery among that take's actual listeners. Differences in panel composition can affect recovery. Eight repeated scripts and five generators limit generalization. The experiment measures reranking of existing takes. Generator training would require a separate test. [All selection results](rerank.json) · [Specialist blend implementation](../../emphasis-adobe/inputs.py)

## Reproduction

From this directory, run the following with NumPy to verify the zero-shot report.

```sh
python -B evaluate.py --scores gemma.jsonl.gz --silence gemma-silence.jsonl.gz
```

For inference we used an Apple M5 Max, Python 3.12, mlx-vlm 0.7.12, mlx 0.32.4, Transformers 5.23.0 and SciPy 1.18.1. The study CSV and waveforms come from revision `5098f7f6234f4502df696987b4569f96738c3da6`. The output files must be new. The optional feature archive takes 1.78 GB and contains layers 4 and 16 at every 40 ms audio token plus the answer position, keyed by clip path. The local study copy is `/private/tmp/lab-first/emphasis-generalist/gemma.npz`. [MLX checkpoint](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) · [MLX-VLM](https://github.com/Blaizzy/mlx-vlm)

```sh
work=$(mktemp -d)
hf download wizzzzzzzzz/E-VOC --repo-type dataset --revision 5098f7f6234f4502df696987b4569f96738c3da6 --include 'data/task3_emphasis/*' 'labels/Task3_Emphasis.csv' --local-dir "$work/evoc"
hf download mlx-community/gemma-4-12B-it-4bit --revision 73bcf09092aa277861d5a191b989b666f7f32e8f --local-dir "$work/gemma"
python -B score.py --model "$work/gemma" --manifest "$work/evoc/labels/Task3_Emphasis.csv" --audio "$work/evoc/data/task3_emphasis" --features "$work/gemma.npz" --output "$work/scores.jsonl"
python -B probe.py --features "$work/gemma.npz" --output "$work/probes.json"
python -B probe.py --features "$work/gemma.npz" --rerank --output "$work/rerank.json"
```

The probe uses the archived scores, the sibling studies' anonymized response counts and specialist outputs, and automatic 20 ms word boundaries in `alignment.npz`. The boundaries are the `spans` field from the sibling alignment script. Each JSON estimate is an array of its mean and the lower and upper endpoints of its 95% interval. [Alignment](../../emphasis-adobe/prepare/score_empha.py) · [Response cleaning](../../emphasis-joint/fit.py)
