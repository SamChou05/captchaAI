# Predicting the next element in a human web demonstration

This experiment asks whether the actions before a two-action handoff help predict which webpage element a person selects next. It uses the official Mind2Web training release. Each demonstration includes the request, a pre-action DOM and the elements annotated for each interaction. The release contains 1,009 tasks. All official benchmark test splits stay outside this experiment. [Mind2Web dataset and license](https://huggingface.co/datasets/osunlp/Mind2Web) · [Original annotation and candidate schema](https://github.com/OSU-NLP-Group/Mind2Web/blob/33bd95caeee7bba22dd08ecc935845e15c5e5dc7/README.md) · [Original study](https://arxiv.org/abs/2306.06070)

The predictor ranks candidate elements on the recorded screen. It sees the instruction and the same DOM information in every condition. Full history includes all earlier human events. Local history restarts after two events. Two additional conditions use a different task's earlier actions or an empty history. The primary outcome is held-out task-average top-one element accuracy. Secondary outcomes include held-out website accuracy, top-five accuracy and reciprocal rank. [Study design](design.md) · [Frozen cohort and source hashes](design.lock.json)

## Results

**Earlier actions helped the ranker identify the next human-selected element.** On 183 held-out tasks from 59 previously seen websites, training and predicting with full history raised top-one accuracy from 11.18% to 13.84%. The paired difference was **+2.66 percentage points** with a 95% interval of **+1.20 to +4.16**. On 196 tasks from 14 unseen websites, the difference was **+3.06 points**, with a website-bootstrap interval of **+1.23 to +5.20**. These are task averages, conditional on the four fitted models. [Paired estimates and all outcomes](results/summary.json) · [Per-task numeric scores](results/task-scores.jsonl.gz)

| History in training | History in prediction | Seen websites, top one | Unseen websites, top one |
|---|---|---:|---:|
| Full | Full | 13.84% | 14.54% |
| Two-action fragments | Two-action fragments | 11.18% | 11.47% |
| Two-action fragments | Full | 11.18% | 11.06% |
| Full | Two-action fragments | 11.82% | 12.15% |
| Other task's earlier prefix and true local suffix | Same construction | 10.88% | 11.22% |
| Empty | Empty | 10.94% | 10.97% |
| Uniform random selection |  | 0.38% | 0.35% |

With the same full history at prediction, the full-history fit beat the fragment-trained fit by +2.65 points on seen websites and +3.48 on unseen websites. With the same fragment history at prediction, the corresponding gaps were +0.64 and +0.67 points, and both intervals included zero. Retaining earlier events in the training data was most valuable here when the predictor could also read earlier events at inference.

The four fits used identical targets from 630 training tasks. Evaluation ranked 1,796,287 candidate entries across 3,051 human decisions. All candidate IDs matched the pre-action DOM. On 123 decisions the release contained no eligible positive element. All 123 scored zero. With full history the annotated element ranked in the top five on 41.55% of steps on seen websites and 40.67% on unseen sites, averaging by task. A single top-ranked choice still missed most human actions.

The human who recorded each original task had access to its full history. This study varies the history supplied to a predictor after recording. The scores concern next-element choices given human-created checkpoints. They do not measure whether a new contributor can produce that checkpoint or finish an entire task.

On a stricter descriptive measure, the full-history ranker selected the recorded element at every step on 0/183 tasks from seen websites and 0/196 tasks from unseen websites. Each step was evaluated on the screen produced by the original human, even after a wrong prediction. [Per-task scores](results/task-scores.jsonl.gz)

## Run on a CPU

Run from this directory with Python 3.12. The training download is approximately 5.9 GB. The local environment, dataset shards and extracted examples are excluded from Git. The release's CC BY 4.0 license is attributed to Deng et al. above.

```sh
python3.12 -m venv .local/venv
.local/venv/bin/pip install -r requirements.txt
.local/venv/bin/python fetch.py
.local/venv/bin/python prepare.py
.local/venv/bin/python -m unittest -v
.local/venv/bin/python study.py --lock
.local/venv/bin/python study.py
```

The lock binds source hashes, code, and every train/evaluation task assignment. The run produces aggregate metrics and paired numerical scores for pseudonymized tasks under `results/`. Each record contains the number of correct selections and attempted steps, without page content, user requests or element identifiers. The within-site uncertainty interval resamples held-out tasks. The unseen-site interval resamples entire websites. Both are conditional on the fitted models.
