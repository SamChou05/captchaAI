# Predicting the next element in a human web demonstration

This experiment asks whether the actions before a two-action handoff help predict which webpage element a person selects next. It uses the official Mind2Web training release. Each demonstration includes the request, a pre-action DOM and the elements annotated for each interaction. The release contains 1,009 tasks. All official benchmark test splits stay outside this experiment. [Mind2Web dataset and license](https://huggingface.co/datasets/osunlp/Mind2Web) · [Original annotation and candidate schema](https://github.com/OSU-NLP-Group/Mind2Web/blob/33bd95caeee7bba22dd08ecc935845e15c5e5dc7/README.md) · [Original study](https://arxiv.org/abs/2306.06070)

The predictor ranks candidate elements on the recorded screen. It sees the instruction and the same DOM information in every condition. Full history includes all earlier human events. Local history restarts after two events. Two additional conditions use a different task's earlier actions or an empty history. The primary outcome is held-out task-average top-one element accuracy. Secondary outcomes include held-out website accuracy, top-five accuracy and reciprocal rank. [Frozen study design](design.md)

The human who recorded each original task had access to its full history. This study varies the history supplied to a predictor after recording. The scores concern next-element choices given human-created checkpoints. They do not measure whether a new contributor can produce that checkpoint or finish an entire task.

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
