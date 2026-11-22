# Reproduce the PhyGround analysis

## Run the numeric study

From this directory, use Python 3.12 and NumPy 2.5.4. All human inputs are numeric per-criterion ratings associated with a stable anonymous worker identifier. The archive carries the clip path and SHA-256 for each candidate, the model predictions and two Codex readers. The feature matrices permit fitting the student without the original files. [Original dataset and CC BY 4.0 terms](https://huggingface.co/datasets/NU-World-Model-Embodied-AI/phyground/tree/daafe35165db3c3f6832d92039c9ae8d6808274a)

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python3 audit.py
python3 run.py --verify
python3 run.py --higher-resolution --verify
```

Omit `--verify` to write the resulting JSON. The verified inputs include 232 distinct source MP4s whose hashes match the pinned Hugging Face LFS manifests. Reported probabilities are in [0,1] in JSON. Selected quality measures have the original 1–5 scale. Lists of three numbers identify the point estimate and 95% paired percentile endpoints, from 5,000 prompt-cluster resamples. Fits, simulated knowledge of a historical vote, model predictions, the collection protocol and rater population are held fixed during resampling. Variability across possible new respondent cohorts remains an external validity question. The pilot task’s ease and timing are unmeasured.

## Files and estimands

- `manifest.json` identifies the case, model, prompt string, path, SHA-256 and votes. The vector for each anonymous participant is [temporal order, persistence, prompt adherence] in that order. We require a complete triple and at least two workers for each of the Veo and Wan versions of a prompt. The benign prompt filter appears in `sample.py`. Three individual records across the full source lack one general criterion. There are 116 distinct prompts in the selected set. `audit.json` includes all counts and the strict user-exclusion counts per fold.
- `phyjudge.jsonl` and `qwen.jsonl` each contain one record per video, with probabilities for ratings 1 through 5 for each criterion. `mass` is the total next-token probability of the five allowed digits. The minimum mass is 0.990 for PhyJudge and 0.998 for Qwen. `laws_phyjudge.jsonl` similarly contains the specific law scores. We use expected ratings for ordinal scoring and probability of 4 or 5 for the binary decision. A disagreement between models means their probabilities fall on different sides of 0.5. `reader/answers.txt` and `reader/replicate.txt` give the six individual Codex scores for the two candidates in the randomized order in `order.json`. An independent reader supplied the first file. The second reader knew the discovery study’s aggregate results and had seen one sample's scores before seeing the strips. Neither saw mappings of source identities or outcomes on the displayed pages. Codex saw nine 148×84 frames per candidate and the shared text prompt. The unit in the source is a multi-question video rating on a three-clip page.
- `frozen.npz` and `frozen4.npz` carry NVIDIA PhyProbe scores for 232 clips and the 116×116 Gram matrix of frozen PE-Core features on Veo outputs. The first uses 8×224 inputs and the second 4×480. The published input setting is 48×480. In the sibling study, 4×480 better preserved scores across scenes, and 8×224 better preserved within-scene ordering on its eight-case check. [Validation](../densecheck.json)
- `common.splits` generates five prompt folds (seed 63140) and removes all workers who appear in the test fold from every train observation. An individual can appear in multiple prompts, so the set of available training ratings varies by fold. This exclusion applies to the new fitting procedure, while the authors' original PhyJudge trained on other model outputs from this same corpus, with overlap in prompts and raters. The authors held the Veo generator out. The pairwise analysis includes Wan, whose labels may have been in that model's training set. The Qwen-base, Codex and PhyProbe controls have separate origins.
- `onsite.py` enumerates all ordered pairs of different respondents for a Veo clip. The source worker’s rating predicts the target worker’s numeric rating or whether it is high (4–5). Each clip has equal weight. The fitted model uses ridge regression on training-standardized features with an intercept and penalty 10. We compare a single PhyJudge score, the primary ensemble (all three criteria from PhyJudge and Qwen, plus PhyProbe), and a richer model with three more scores from the Codex mean. Each model can receive one extra source rating or its binary compression. For `keys.py` two other participants form a key when both thresholds agree. The visitor and models answer on exactly those keys. We average over all assignments with three distinct participants.
- `transfer.py` draws one source rating per clip on 64 training clips, 200 times per fold. We train ridge score predictors and assess all target workers on new prompts. Controls use shuffled labels, automatic labels on the same items, the frozen judge, shifting the judge’s predictions by the observed mean residual, and calibration of the single model. The feature-only learner uses centered kernel ridge on PE-Core features, with a penalty of mean centered feature squared norm. Selecting the top half means keeping the highest predicted half in each test fold, with fractional allocation for ties. Selected scores are means over the test workers on the retained clips. Binary-only and ordinal learners are scored on the same decisions.
- `pairs.py` enumerates index quadruples, one source and one evaluation worker for each clip. The sets of source and evaluation workers are disjoint. A person can supply ratings for both clips in the same role. The 64-case same-source sensitivity requires one source worker who rated both clips. The human input PTV signal is the difference of the two timing assessments. The test preference is the difference of two other workers' composite scores for that pair, where the composite is the mean of all three general ratings. We measure decision agreement (ties get 0.5), and expected composite of the selected clip. `dpostudent.py` measures the analogous transfer from 32 training pairs. The expected test preference there is taken over the full cross product of available workers because test cases supply no new input ratings.
- `substitute.py` applies the paper’s sum of three criteria as a fixed rule. Alternatives replace one score for a uniformly selected candidate, or one criterion on both candidates. Margins are computed before rounding. The margin filter uses the paper's one-point threshold on the sum. `check_formula.py` compares to replacing the same terms with other models and with a distribution of responses on different prompts from the same generator pair. The source paper uses aggregate scores from at least two raters per output. Here the source of each input rating is one person and the target of each rating is another. [Original DPO formula](https://arxiv.org/html/2605.19242#S3.SS2)
- `laws.json.gz` stores individual law-specific ratings for the selected Veo clips, excluding law entries marked inapplicable. `laws.py` examines 403 clip–law combinations with at least two scores, pooling calibration across laws with criterion intercepts. `broad.json.gz` stores general scores for all eight generators across 151 prompts retained by the same filter. `broad.py` finds 422 pairs with at least two workers who rated both clips with complete triples. Two other potential pairs had an incomplete criterion. It compares relative preferences by one worker with the full three-score criterion of another worker, including a historical model-identity mean as a control. The raw orderings come from ratings instead of a direct preference question. We aggregate by prompt.

## Rebuild the features

Work from a scratch copy of this folder. The first download requires huggingface-hub. Media retrieval uses requests. The adapter and converted Qwen weights total about 6.1 GB. The instance files are linked under the pinned dataset path. We used the released PhyJudge LoRA (rank 32, alpha 64) over MLX Qwen3.5-9B 4-bit. The 250 target modules comprise 500 tensors, all loaded with shape checks. The original checkpoint expects a full-precision base. Our analysis uses the actual adapter over a quantized base, the authors' prompts and sub-questions, and 12 evenly spaced frames at 288×192 per clip. The authors use 4 fps at a larger resolution. We score the five permissible digit tokens after pre-filling the prescribed JSON key and space. This produces a soft rating for each criterion. It approximates the published system on a Mac. The original model authors report 3.3% relative bias for their judge vs 16.6% for Gemini 3.1 Pro on aggregate human scores, a different metric from per-item accuracy. [Model](https://huggingface.co/NU-World-Model-Embodied-AI/phyjudge-9B/tree/98222e46ff1d87f1bd91fb750f1964503f29c6f5) · [Qwen conversion](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [Source paper](https://arxiv.org/html/2605.10806)

```sh
python3 source.py data
python3 sample.py inputs
python3 detail.py inputs
python3 source.py model
python3 judge.py qwen
python3 judge.py qwen --base
python3 judge.py qwen --laws
python3 packet.py
```

The model stages require MLX 0.32.4, mlx-vlm 0.7.12, PyYAML and OpenCV 5.0. They resume saved lines. Existing numeric predictions should be omitted from the scratch copy for a fresh inference run. Packet rendering additionally uses Pillow. Reuse the saved reader responses to reconstruct the study. If asking a new automated reader, use `instructions.txt` and preserve the new answers separately. The host paths in that text refer to the original run. The article’s screenshot and source describe the original survey. [Survey interface](https://github.com/NU-World-Model-Embodied-AI/PhyGround/blob/main/evals/human_eval/screenshots/07_rate_group.png)

With PhyProbe dependencies and weights staged in the parent folder, run

```sh
python3 ../probe.py inputs.json probe8 --frames 8 --size 224
python3 ../probe.py inputs.json probe4 --frames 4 --size 480
python3 run.py --extract probe8
python3 run.py --extract probe4 --higher-resolution
python3 audit.py inputs
python3 run.py
python3 run.py --higher-resolution
```

The larger features and video files remain in scratch storage. This repository holds the answers, metadata, kernel and model scores needed for the row-level and model-learning comparisons. [Parent encoder setup](../PROBE.md)
