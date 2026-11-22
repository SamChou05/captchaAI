# Reproduce the help-timing comparisons

The archive contains numeric model scores indexed by public source row and aggregate results. The scripts fetch no private data and need no recordings. Run from this directory with Python 3.12, NumPy 2.3.5, SciPy 1.18.1 and scikit-learn 1.9.1. Download the three public, participant-consented data files into scratch space. The readers check their SHA-256 digests. [PITCH data and MIT terms](https://github.com/Social-Futures-Lab/pitch/tree/6413b59ac9eca1e056c192a786f059076f91cb74/data) · [RealHumanEval data card](https://huggingface.co/datasets/hsseinmz/realhumaneval/tree/022f90390fddc07b9f6c5bb275127d084b994efc)

```sh
D=/private/tmp/lab-first/gui-help
mkdir -p "$D"
P=https://raw.githubusercontent.com/Social-Futures-Lab/pitch/6413b59ac9eca1e056c192a786f059076f91cb74/data
R=https://huggingface.co/datasets/hsseinmz/realhumaneval/resolve/022f90390fddc07b9f6c5bb275127d084b994efc
curl -fLsS "$P/pitch-benchmark-data.json" -o "$D/pitch.json"
curl -fLsS "$P/human-baseline-data.csv" -o "$D/outsiders.csv"
curl -fLsS "$R/autocomplete/autocomplete_data.csv" -o "$D/auto.csv"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
python -m pitch.analyze "$D" pitch/margins.jsonl > "$D/fixed-result.json"
python -m pitch.menu "$D" pitch/menu.jsonl > "$D/menu-result.json"
python -m autocomplete.analyze "$D" autocomplete/margins.jsonl > "$D/auto-result.json"
diff pitch/results.json "$D/fixed-result.json"
diff pitch/menu-result.json "$D/menu-result.json"
diff autocomplete/results.json "$D/auto-result.json"
```

## PITCH

[Source preparation](pitch/source.py) joins the 330 outsider rows to 196 messages by knowledge item ID. It checks the conversation ID, set of ideal turns, and turn numbering. The reader app records the count of visible turns at the time of selection. The recorded turn therefore matches the final visible turn, starting at one. Earlier turns are visible and later turns are hidden. Only message text and the visible conversation appear in the prompts. The message was authored with hindsight and neutralized before replay. Original participants see the full chat in their annotation interface. The paper describes an incentive for outsiders to choose within the earliest-to-latest envelope. [Turn handling](https://github.com/Social-Futures-Lab/pitch-human-baseline/blob/3cf494361fd9fd8fa40467b861d2080e7fc3ba97/js/app.js#L201) · [Message field](https://github.com/Social-Futures-Lab/pitch-human-baseline/blob/3cf494361fd9fd8fa40467b861d2080e7fc3ba97/js/data.js#L45)

- The [fixed-turn analysis](pitch/analyze.py) treats each message equally. Primary turn 15 and shorter turn 5 are within every conversation. The author provides a retrospective ideal and window for each message. An outsider bit is one if the outsider has already sent the message, including the present turn. A member bit comes from the corresponding label of a nonauthor, preferentially sampled from the pre-deliberation judgments where available. For binary outcomes, drawing a Bernoulli at the observed fraction is equivalent to drawing one archived judgment uniformly. We never treat a sampled vote as a new observation. The outsider considered three proposals and Qwen sees one per prompt in this analysis.
- Context features are scenario, Qwen's log odds for both questions, overlap of proposal words with the full prefix and last three turns, and log lengths of prefix and proposal. Domain-only, raw Qwen, and domain plus calibrated Qwen serve as controls. The context model learns from 64 original author bits. The received-label arms have an additional bit for each training and test message. The outsider-training arm learns from 64 outsider bits and needs only automated features at inference. Its label represents a send by the probe turn. Ridge logistic fitting uses C = 0.1, one half-positive/half-negative pseudo-observation at the mean features, and training-only standardization.
- The [first-send analysis](pitch/menu.py) groups records by outsider and conversation. Of 113 groups, 105 have three entries. Three have a tie at first send. The remaining 102 have a single first choice from three pending proposals. Qwen sees all three with the same prefix and yields A/B/C scores. We average probabilities across all three cyclic rotations after restoring the source order. The classifier learns to rank the three messages using that probability, the two overlap features and log message length. Training uses 64 menus with the actual choice or Qwen's choice. Each choice supplies a binary indicator per candidate. The decision is the candidate with the largest fitted score. The test target is the selected candidate's author window. We also report secondary mean endorsement among the other members, including post-deliberation labels.
- Five folds hold out connected groups defined by shared conversation, topic prompt or outside reader. This gives 20 groups for fixed turns and 19 for menus. Cross-chat identity of original authors is unavailable. We average the scores over 50 draws of 64 training items per fold, with seeds in the scripts. The 95% intervals resample groups 5,000 times, conditional on the fitted models. The claims concern a fixed proposed message. The data do not identify the effect on the conversation of sending it.

## RealHumanEval

The [sampler](autocomplete/sample.py) uses the first logged unsolicited offer during the common sum-and-product tutorial from each participant. The archive has 5,204 rows across 83 programmers, versus 5,207 suggestions in the data card. Two programmers lack the tutorial observation. The other common exercise, even/odd counting, supplies an optional prior history. We predict every eligible unsolicited offer after these two exercises, excluding authentication and encoding exercises. The final set has 3,151 offers, 238 programmer–exercise pairs and 13 target exercises. We trained and tested only on the original acceptance flag. Timestamp order determines the earlier responses. Identity and timestamps stay out of the model features. [Telemetry interpretation](https://github.com/clinicalml/realhumaneval/blob/29de154c63003532bc8c26437b509b7b3e481790/analysis/data_utils/process_data.ipynb)

[Analysis](autocomplete/analyze.py) crosses five programmer folds stratified by generator with leave-one-exercise-family-out, combining three table-transform variants for 11 families. A second analysis holds out people while allowing exercise-specific priors. For the main comparison, both arms have Qwen scores for the tutorial and current suggestion, lengths of both proposals and their prefix/suffix, newline counts, recorded mean generator log probabilities, generator indicators, and current offer ordinal. One arm adds a binary indicator of the first tutorial acceptance. A donor control substitutes the nearest training person's response to their own first tutorial offer with the same generator, preferring identical prefix/suffix (39/81), then nearest standardized proposal length and Qwen score. An optional history arm also uses the number and acceptance rate of earlier automatic offers on the shared second exercise. All models use ridge logistic regression with C = 0.1. Within each person we weight exercises equally, and within each exercise we weight offers equally. We average people equally and use a paired bootstrap independently resampling people and task families 5,000 times. The precision metric describes the highest-scoring fifth of offers by this weighting. All outcomes come from the original display policy.

## Optional local model inference

Use the cached Qwen3.5-9B-MLX-4bit checkpoint with MLX 0.32.4, mlx-vlm 0.7.12 and Transformers 5.23.0 on Apple Silicon. The model's one-token log odds come from the first decoding step with thinking disabled. The autocomplete prompt includes the code before and after the cursor and the proposed snippet. The model receives no identity, outcomes or future interaction. [Pinned weights](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [Model runner](judge.py)

```sh
Q=/private/tmp/lab-first/video/qwen
export HF_HUB_OFFLINE=1
python judge.py prefix "$D" "$Q" "$D/fixed.jsonl"
python judge.py menu "$D" "$Q" "$D/menu.jsonl"
python judge.py autocomplete "$D" "$Q" "$D/auto.jsonl"
```

The recorded scores cover 784 fixed-turn prompts, 306 rotated menus and 3,232 autocomplete prompts. An initial sample of three offers per person and exercise was expanded to all offers before examining effects. The autocomplete file can have a different row order on rerun. Scoring joins by index. We downloaded the pinned inputs afresh and reproduced all three aggregate results byte for byte from archived scores. The consolidated inference runner also reproduced the first ten predictions per mode exactly. No GUIDE labels or raw recordings enter these tests.
