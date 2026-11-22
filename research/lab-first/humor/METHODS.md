# Reproducing the humor studies

The [compact evidence](evidence) contains human rating counts, anonymized choices, scores, and source indices. The cartoons and caption text stay with the original publishers. From the study directory, use Python 3.12 with NumPy, pandas and scikit-learn. To reproduce the reported JSON from the numerical inputs, run the following.

```sh
cd evidence
PYTHONPATH=../code VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python ../code/report.py
```

For complete reconstruction, copy the contents of `code` to a fresh temporary directory as below. The [manifest](code/sources.json) pins the source versions and SHA-256 checksums. The Qwen weights account for about 7.5 GB of the download. We used requests, PyArrow, Pillow 13.0.0, PyTorch 2.15.0, transformers 4.57.6, peft 0.17.1, NumPy 2.5.4 and scikit-learn 1.9.1. The specialist inference used Apple MPS in BF16. The other analyses use the CPU. The released adapter sets some optional PEFT settings added after 0.17.1, which logs a compatibility warning. We observed identical scores on a second complete inference pass over the primary panel.

```sh
humor_dir=$(mktemp -d)
cp code/* "$humor_dir/"
cd "$humor_dir"
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
python acquire.py
python prepare.py > audit.json
python cohorts.py > cohort_times.json
python score.py panel.json expert.json
python score.py cold_panel.json cold_expert.json
python assemble.py
python report.py > results.json
```

## Original votes and the model reader

The [NEXT archive](https://github.com/nextml/caption-contest-data-api) includes individual votes for competitions 497 to 586 with gaps. The [NeurIPS release](https://huggingface.co/datasets/yguooo/newyorker_caption_ranking) includes the matching artwork for 22 of its validation and test contests. Thirteen of these are in validation, nine in test, with zero overlapping the released training cartoon IDs. The [specialist](https://huggingface.co/HumorR1/rm-qwen25vl-3b-nodesc) reports training on 20,000 pairs from the training split and tracking validation performance. Its evaluation on the validation cartoons has this selection history. The published checkpoint card reports 66.35% agreement over 2,000 validation pairs chosen by ranking gaps. Our broader sample selects captions independently of their score among eligible items. We used the exact prompt given in the model card, the base processor with a cap of 256 image tokens, and the last non-padding token passed through the learned scalar head. [Specialist training implementation](https://github.com/Broyojo/humor-r1)

Within each contest we merge identical stripped caption strings, retain valid 1/2/3 ratings, and keep the earliest query timestamp for each participant ID and caption. No participant ID appears in two of the 22 cartoons. A deterministic hash partitions these IDs into an input group and a completely separate reference group. We use the earliest retained query for each ID as a proxy for a first rating. The recorded response time is in seconds, calculated by the original application. Response duration here is conditional on submitting a vote. The source assigns captions adaptively, so the two panels are selected populations. We required ≥32 input and ≥32 reserve ratings, plus ≥1 first response in the input group on the primary panel and ≥8 in the second. We sampled uniformly across the eligible captions. The second panel excludes the original captions. Its higher observed ratings are consistent with the way the original contest allocated additional impressions. [Original collection methods](https://github.com/nextml/caption-contest-data-api) · [Panel protocol](PLAN.md)

A Codex reader in this research session saw the original cartoon scaled to fit 480×350 and the randomly ordered captions for that cartoon, with 16 captions per primary cartoon and eight per follow-up cartoon. The reader assigned each an integer 0–9 for likely humor to the audience, with ties allowed. It saw the source paper’s aggregate performance and data layout before starting and saw the first panel’s results before the second panel. A format check showed two top captions from contest 543, neither of which appeared among the 480 selected captions. Individual scores and labels were hidden during each panel reading. The public content may be familiar to pretrained models. The reader saw more candidate captions at once than an individual visitor did. For SemEval it made a forced choice in a seeded display order. It saw the source prompt or headline, both candidates, and three extracted frames for GIFs. The human evaluators could watch the animation. For the headline study the reader saw the 40 texts in randomized order with source hidden and scored 0–9. Three human-authored texts had been visible during a format check. The target evaluation concerns the 20 model-authored headlines. One Codex reading per item leaves variation across judges open. [Reader scores](code/readers.json) · [Headline procedure](code/plos.py)

## Decisions and uncertainty

For each of 100 draws we sampled 1, 3, 8 or 32 distinct ratings without replacement per caption from the input pool. In the primary panel 39,187 input votes and 38,975 reserve votes cover 352 captions. For a four-caption shortlist, we choose the highest predicted rating. We compute the exact average over all four-caption subsets, with ties broken uniformly, using the combinatorial probability each candidate wins. The metrics are the reserve group’s mean rating and share giving the highest rating to the pick. Cartoons receive equal weight. We also report human-only picks, ties broken with the combined model, and an oracle evaluated on its own reference outcomes. The ensemble fits ridge regression on within-cartoon-centered specialist score, Codex score and log caption length. We fit coefficients using all reference means on the other contests. The model with human feedback adds the k-vote mean for the candidate being judged. This is an estimate of immediate selection value conditional on a historical calibration corpus.

Separate transfer experiments train on 64 distinct captions from other contests. Each label is either an original vote, a mean of several votes, or a model score. A three-feature selector trains on four historical cartoons of 16 captions. Its richer counterpart uses a kernel consisting of the centered 2,048-dimensional hidden state and the three scalar features, normalizing each block on the training inputs. It samples 64 captions across the other 21 cartoons and fits a within-cartoon-centered ridge regressor with penalty one. Test-time selection uses the target cartoon, captions and model predictions. The 5,000-sample intervals resample cartoons conditional on the models and observed rater pools. Overlapping training folds and reuse of raters across a cartoon’s captions limit how far to extrapolate. [Transfer code](code/transfer.py) · [Candidate selection](code/analyze.py)

For [SemEval](https://github.com/pln-fing-udelar/mwahaha-vote-webapp/releases/tag/v2026.02.22), group by prompt and both exact candidate strings, use the earliest decisive comparison from each session and take the first two distinct sessions. Model identity strength uses logistic regression on other prompts excluding all repeated evaluation prompts and the two raters in the current test pair. It is an additional prior available to the model developer. Intervals resample prompts. The all-session audit includes skips and ties, and uses elapsed time between submissions as an approximate duration. The first response lacks a start timestamp. Run `python semeval.py` to write the blinded text panel and `python get_gif.py` to retrieve the 36 public GIFs for the visual panel.

For [Gorenz and Schwarz’s headline study](https://osf.io/hvtgc/), we use the authors’ Study 2 data. We split 217 respondents into 108 input and 109 evaluation respondents across 200 random draws. Each rated ten of the 40 headlines. The reported mean is the expected independent rating of the selected item among all four-way subsets of the 20 GPT items. Our sensitivity range varies both the respondent split and the sampled input votes. The fixed-split interval resamples evaluation respondents with replacement while retaining predictions averaged over training vote draws. Results are conditional on 20 generated headlines from one prompt. The JSON also reports a selector trained to combine Codex with human ratings of the 20 Onion headlines and transferred to the generated ones. Run `python plos.py` for the randomized reader panel.
