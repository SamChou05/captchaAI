# Reproducing the tappability study

## Prepare the compact archive

Copy this folder to a scratch directory and run `PYTHONPATH=. python unpack.py` once. This retrieves Google’s 440 KB source CSV at a pinned revision with curl, verifies its SHA-256 and joins it to the archived metadata projection. For offline setup, supply the pinned CSV at `data/tap.csv` before running the same command. The archive includes model predictions, derived metadata and review decisions. The large source screenshots, pretrained weights and raw human vote CSV are available from their original hosts. The first evaluation command below rebuilds per-screen triage records. All downstream checks then run offline.

## Replay the frozen predictions

Python 3.12, NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1 are sufficient. Run from this folder. The replay redoes calibration, intervals, vote enumeration, model comparisons and design decisions. It runs offline without model weights, images, or API access.

```sh
export PYTHONPATH=.
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
python evaluate.py --check
python replicate.py --check
python pairwise.py --check
python active.py --check
python alternative.py --check
python transfer.py --check
python verify.py
```

The `--check` flag compares against saved JSON results. For a different platform, compare point estimates and intervals to appropriate floating-point precision if an exact comparison fails. The inputs are `items.jsonl`, `hierarchy.npz`, `dino.npz`, `qwen.npz`, `neighbors.jsonl`, `visual/blind_key.jsonl`, `visual/blind/answers.csv`, `pairs/answers.csv`, `replication/keys.json` and both `replication/*/answers.csv` files. The independent checks additionally use `data/tap.csv`, `visual/qwen.jsonl`, `triage_*.jsonl` and `results.json`. The case-sensitive labels B/P in the pairwise packet refer to the blue or pink target. `verify.py` enumerates the 20 possible ordered pairs of distinct raters for every test item, plus all second-candidate outcomes for each simulated screen decision. It also replaces test labels with their inverses and confirms the fitted prior and update weight are identical.

## Regenerate support data and predictors

Use a scratch directory. Source screenshots, hierarchy and model weights are recoverable by following [Rico join instructions](data/README.md) and [Qwen instructions](visual/README.md). Reconstructing Rico needs a 6.47 GB source download. The original local DINOv2 inference used PyTorch 2.15.0 and Transformers 5.2.0 with float16 on Apple MPS. Its script also accepts `--device cpu`. The Qwen environment is separate. Reuse the frozen Codex answers, which record the exact judgments from individual blinded contexts. A new reader may produce different answers. The hosted Codex model’s exact checkpoint identifier is unavailable. Use the same fixed `visual/late_screens.txt` for the original pilot packet.

```sh
python data/prepare.py
(cd visual && python prepare.py)
python weights.py
python embed.py
```

The original DINOv2 inference began on the first 16,792 downloaded elements and then processed the 1,875 remaining elements. The original two batches of screens follow their order of arrival in the archive. The script uses `dino_late.txt` to recover these batches in one invocation. The script resumes from the saved `cache/dino.npz`. Begin with an empty cache for a different model or dataset. The JPEG resolution is 540×960 or 1080×1920 and the hierarchy coordinate system is 1440×2560. For each element, DINOv2 combines the full screenshot CLS vector at 224×392, fractional-area pooling of its patch features over the box, and the CLS of an expanded 196×196 local crop. Qwen sees one 288×512 screenshot with the target outlined and receives a yes/no prompt. Its features are the last prompt token representation, and its score uses the relative logits for the two answers. Both methods use pixels as their only input from the screenshot after locating the target. [Pinned DINO checkpoint](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [Pinned Qwen checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

After running Qwen per its instructions, train the following predictors. The 120 pilot Codex training items are held out of all underlying model fits. All 230 test app packages are disjoint from both training and validation. The field `label` in Google’s CSV is majority perception. The models learn the fraction of positive votes from the training items. The metadata predictor uses geometry, class, structural flags and text features from the hierarchy. The two embedding models use a normalized RBF kernel with up to 1,500 Nyström landmarks chosen from training. Logistic calibration combines the sources on validation. The update weight uses out-of-fold predictions over validation apps. Additional model training and calibration are fully specified in `train.py` and `evaluate.py`.

```sh
python train.py hierarchy
python train.py dino
python train.py qwen
python evaluate.py
python replicate.py --render
python pairwise.py --render
python replicate.py
python pairwise.py
python active.py
python alternative.py
python transfer.py --match
python verify.py
```

The two rendering commands need Pillow (13.0.0 was used for the larger Codex packets). They rebuild the original sheets for independent readers. Each reader received only whole sheets and the instructions, in a fresh context. All answers are from models. The historical human votes appear in the source dataset. One Codex reader forecast tap probability for 120 train and 200 test elements, two other readers forecast 200 validation and 600 different test elements, and a fourth chose between two clickable controls on each of 293 screens. Each new item in the larger comparison received one forecast from a single reader. The 600-item sample was fixed after seeing the first 200-item result. See [analysis plan](PLAN.md) for amendment timing. To match the original dataset versions and media checksums, keep the frozen `visual/blind_key.jsonl` and `replication/keys.json` available for comparison.

## Interpretation of the outputs

- `results.json` covers metadata alone, metadata with DINO, the full Qwen stack, and the 200-item blind pilot. Each has counts, prior scores, update weight, before/after scores, app-level uncertainty, triage decisions and the standalone vote. `triage_*.jsonl` records both candidates and the branch on which the one-vote intervention switches. `replication.json` reports the stronger Codex comparison on 600 distinct items.
- `alternative.json` compares using one new human judgment with adding Qwen or Codex as an automated estimate. `pairwise.json` reports the direct two-target Codex choice. `active.json` allows the algorithm to query either contender when a vote can change which control is triaged. These are supplementary diagnostics.
- `transfer.json` reports the 128-vote calibration experiment and the residual update from a visually similar control on another screen of the same app. `neighbors.jsonl` holds deterministic matches, including similarity and both IDs. The batch experiment uses 100 matched draws and app-cluster intervals conditional on the training bank. The 5,000 cluster resamples use app package as unit. Five responses per item provide 20 ordered pairs for exact evaluation. These pairs share people and receive a single item's weight.
