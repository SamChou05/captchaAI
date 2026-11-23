# How much human action history should a web ranker receive?

This follow-up compares two-action fragments with rolling windows of two or four actions and a full joined history. An additional matched pair of rankers tests whether the text of previously selected elements and entered values adds information beyond the roles and operation types. The outcome is selecting the annotated next element from the same pre-action screen. [Frozen comparison plan](design.md)

All fits use the same 630 training tasks, targets and CPU training recipe as the [initial human-history study](../). The official cross-task, cross-website and cross-domain releases are reserved for evaluation. The authors distribute them in a password-protected archive to limit exposure. The runner verifies the official archive hash and processes the documents under an ignored local directory. Shareable outputs contain numeric counts and pseudonymous task identifiers. [Official Mind2Web usage instructions](https://github.com/OSU-NLP-Group/Mind2Web/blob/33bd95caeee7bba22dd08ecc935845e15c5e5dc7/README.md) · [Dataset and CC BY 4.0 attribution](https://huggingface.co/datasets/osunlp/Mind2Web) · [Deng et al., Mind2Web](https://arxiv.org/abs/2306.06070)

## Results

**The primary replication was inconclusive.** On 177 official cross-website tasks, full history selected the human's next element on 11.36% of steps and fragment history on 10.94%, averaging by task. The paired difference was **+0.41 percentage points** with a 95% interval of **−3.50 to +4.37** across 10 websites. Full history ranked the right element in the top five on 40.51%, compared with 34.85% for fragments. Top-five accuracy was secondary. [Paired estimates and payloads](results/summary.json) · [Anonymized task scores](results/task-scores.jsonl.gz)

| History available to the ranker | Official cross-task | Official cross-website | Official cross-domain | Mean history bytes, cross-website |
|---|---:|---:|---:|---:|
| Two-action fragment, zero or one previous event | 10.71% | 10.94% | 11.40% | 17.6 |
| Last two completed events | 10.80% | 10.56% | 11.98% | 56.4 |
| Last four completed events | 12.60% | 11.79% | 13.58% | 95.1 |
| Full joined history | 13.30% | 11.36% | 13.55% | 157.7 |

The percentages are task-average top-one accuracy. On the cross-task split, full history improved on fragment history by **2.59 points** (95% interval +1.30 to +3.90). On the cross-domain split the observed gain was **2.15 points**. That split has 912 tasks but just two distinct domain labels, so uncertainty about performance in other domains remains substantial.

A four-action window used 36–48% fewer mean history bytes than full history across these splits. Its observed accuracy was 0.70 points below full history on cross-task, 0.43 points above on cross-website, and 0.03 points above on cross-domain. On cross-website the interval for full minus four actions was −2.85 to +1.77 points. The data support testing a four-event payload with a buyer; the size of an acceptable performance loss still depends on the application.

In the matched content comparison on cross-website, retaining selected-element labels and entered values yielded 11.65% accuracy. Retaining the sequence of operation types and roles yielded 9.83%. The paired difference was +1.83 points (95% interval −0.01 to +3.74). Mean payload size fell from 157.7 bytes to 84.0 bytes when text was removed. This comparison uses the richer structural representation in both fits.

The six fits used the same 146,826 sampled training candidate rows. The three official splits contributed 1,341 complete evaluation tasks, 9,378 human decisions and 5,268,930 candidate entries. All 499 decisions lacking an eligible positive candidate scored zero. No official record shared a task ID, action ID or exact normalized instruction with any task used earlier. These are offline next-element predictions on checkpoints reached by the original human.

## Reproduce

Prepare the first study's training shards, local virtual environment and locked split, following its README. From this directory run:

```sh
../.local/venv/bin/python fetch_official.py
../.local/venv/bin/python -m unittest -v
../.local/venv/bin/python experiment.py --lock
../.local/venv/bin/python experiment.py
```

The archive is 568 MB. The run streams recognized JSON members through the system `unzip` command without extracting raw files into the repository. The lock binds all official task memberships, source hashes and duplicate flags. Each history condition trains once. The fitted weights stay fixed across the three evaluation splits.
