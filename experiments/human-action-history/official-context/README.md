# How much human action history should a web ranker receive?

This follow-up compares two-action fragments with rolling windows of two or four actions and a full joined history. An additional matched pair of rankers tests whether the text of previously selected elements and entered values adds information beyond the roles and operation types. The outcome is selecting the annotated next element from the same pre-action screen. [Frozen comparison plan](design.md)

All fits use the same 630 training tasks, targets and CPU training recipe as the [initial human-history study](../). The official cross-task, cross-website and cross-domain releases are reserved for evaluation. The authors distribute them in a password-protected archive to limit exposure. The runner verifies the official archive hash and processes the documents under an ignored local directory. Shareable outputs contain numeric counts and pseudonymous task identifiers. [Official Mind2Web usage instructions](https://github.com/OSU-NLP-Group/Mind2Web/blob/33bd95caeee7bba22dd08ecc935845e15c5e5dc7/README.md) · [Dataset and CC BY 4.0 attribution](https://huggingface.co/datasets/osunlp/Mind2Web) · [Deng et al., Mind2Web](https://arxiv.org/abs/2306.06070)

## Reproduce

Prepare the first study's training shards, local virtual environment and locked split, following its README. From this directory run:

```sh
../.local/venv/bin/python fetch_official.py
../.local/venv/bin/python -m unittest -v
../.local/venv/bin/python experiment.py --lock
../.local/venv/bin/python experiment.py
```

The archive is 568 MB. The run streams recognized JSON members through the system `unzip` command without extracting raw files into the repository. The lock binds all official task memberships, source hashes and duplicate flags. Each history condition trains once. The fitted weights stay fixed across the three evaluation splits.
