# Replay GeckoNum Task 3

The project archive runs offline without image files or model weights. `task3.zip` contains seven byte-identical CSVs from Google's Task 3, repackaged from the [pinned Google DeepMind release](https://github.com/google-deepmind/geckonum_benchmark_t2i/tree/c28e751a11f8b0b5f7f84433cce114749f63df9f/annotations). The original benchmark data are copyright 2024 DeepMind Technologies Limited and licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the [GeckoNum paper](https://arxiv.org/abs/2406.14774) for the source data and protocol. The typed question list, 507 model guesses and local Qwen scores are from this reanalysis. Raw labels and questions retain the original content. Our groups are fixed in `pairs.py`. Appendix instructions and screenshots were inspected on the paper site. No new participants were involved.

## Recalculate with the saved judgments

Use Python 3.12 with NumPy 2.3.5, SciPy 1.18.1, Pillow 12.3.0 and requests. From the archived folder run

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python audit.py --check
python analyze.py color --check
python analyze.py codex --check
python analyze.py all --check
python analyze.py strict --check
python novelty.py --check
python rank.py --check
python finalists.py --check
python breakdown.py --check
python verify.py
```

All ten commands passed on a clean copy. `trial.py` builds the source respondent panels and enumerates all choices of two prior respondents, one additional respondent and two evaluators. `fit.py` calibrates probabilities on other generator families using logistic loss with L2 penalty 0.5. It collapses identical within-image feature states using their exact weights. Each training image has total weight 1. Features include Qwen's two marginal probabilities, both possible conditional probabilities of B given A, question-text indicators, question cohort, old A mean and, in the existing-label arm, old B and remaining ratings. The extra input in the updated model is B. Its prediction is used when A passes under the gated policy. The novelty check also grants the third A in both models. The first-fact model is fitted from image and text features without same-image ratings. The strict group split also removes the noun. The term 'new' in the results means the prior human answers on all questions other than A are concealed. The two reference answers give an empirical probability for an individual yes. Hard prediction ties receive half credit. Brier is expected squared loss against that individual answer.

The 5,000 paired bootstrap draws resample source prompts, retaining models and roles within a prompt. Results with just four color prompts provide per-prompt effects. `results.py` draws eligible role assignments for each group of five competing images, with two raters in the reference set per image and their IDs globally absent from the seed and query sets of all five. It uses 500 draws from randomly generated feasible assignments. `finalists.py` uses a similar exclusion under exact enumeration of possible roles for two candidates from different generator families. The original generator ranking replay in `rank.py` has disjoint people per image, allowing the same person to be used in different roles across distinct images. IDs can recur across calibration and test for different images. Any interval conditions on the source rater pool, prompts and trained models. The protocol amendments identify exploratory decisions. [Plan](PLAN.md)

## Rebuild model decisions

The original source images are publicly distributed in the [Google bucket](https://storage.googleapis.com/geckonum_t2i_benchmark/index.html). Work from a scratch copy of this folder. `fetch_images.py` downloads only the 1,975 Task 3 images actually in the annotations and verifies SHA-256 against the frozen `image_hashes.json.gz` manifest. The compressed original images require about 1.1 GB. The precomputed Qwen scores require about 65 KB compressed. Uncompressed JSONL files take precedence if available.

```sh
export PYTHONPATH=.
python fetch_images.py
python pairs.py
python reader.py --render
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir cache/qwen
python score_model.py cache/qwen --batch 8
python score_model.py cache/qwen --binary --batch 7
```

Qwen used Apple Silicon, MLX-VLM 0.7.12 and the [pinned 4-bit model](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631). The 140 color examples used batch 12 in the initial run. The remainder used batch 8, and the additional 367 standalone B calls used batch 7. The script resumes from saved uncompressed responses. Each item has one joint logit per possible response and the total answer-token probability mass. Qwen also scores both original binary questions separately for the color images. The separate binary B results on the additional 367 items are in `binary.jsonl.gz`. Whole images are resized to 320×320 for colors and 256×256 for the others. The two scored words are Yes and No. The exact instructions and lack-of-evidence rule are in `pairs.py`. Hardware and batch shape can change logits slightly. The archive reproduces the actual results from frozen outputs.

The Codex reader in this research context saw only the image tiles and question pairs during judging. It already knew the paper, example rows and aggregate statistics. Individual image outcomes were hidden until the response file was frozen. The reader answered the two literal questions as a four-way choice. It saw 19 sheets with up to four rows of seven 240×240 tiles each. A row shares one question pair. The final sheet has a single row. `cache/reader.json` lists the questions per row. `reader.txt` contains one string per row, with A/B/C/D for yes–yes, yes–no, no–yes, no–no. It is a record of one model pass with an unspecified checkpoint. The reader returned a symbol for a combined answer. The historical users answered two separate questions. For a fresh comparison, conceal filenames and ratings, use the exact `INSTRUCTION` and `OPTIONS`, and present the sheets in numerical order. A separate human one-tap trial and its timing would require prospective collection.
