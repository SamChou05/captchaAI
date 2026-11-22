# MolmoPoint on GeckoNum relative and approximate quantities

**686 images, 1,133 category queries.** The delivered [molmo.jsonl](molmo.jsonl) retains counts for each named object in menu order. The manifest covers 447 comparisons between two objects and 239 single-object amount questions. It supplies 23 distinct menus and opaque IDs, without a split field. The model sees only the image and the question for its branch. Human answers, generating prompts, requested quantities and other outcomes remain outside the inference path. No label-based training or tuning. [DeepMind benchmark](https://github.com/google-deepmind/geckonum_benchmark_t2i) · [Benchmark paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4a70f0c8443593ca59a88ebc8a937ed6-Abstract-Datasets_and_Benchmarks_Track.html)

## Output

Each row corresponds to the same row of the original manifest.

| Field | Meaning |
|---|---|
| id | Opaque image ID |
| entities | One or two plural object names, in their original menu order |
| counts | Primary counts aligned to entities, using returned points or a clear numerical statement. 0–19 are exact predictions, 20 denotes 20 or more. Null indicates an unresolved parse. |
| direct_counts | Uncapped direct numeric predictions aligned to entities. Null indicates an unresolved parse. |
| choices | Original option numbers, [0,2,3] or [0,1,2,3,4] |
| menu_choice | Selected option number from a separate model pass over the full menu |
| menu_probs | Softmax over the valid next-token option numerals, aligned to choices. These are uncalibrated. |

For two objects the first count refers to the category that precedes “than” in the comparison options. If both counts equal 20, the relation is indeterminate under censoring. A point count of zero indicates the model predicted absence. For menus with one object, the count question includes its location in the scene. Mappings from counts to “few” and “many” are for the independent evaluator to determine. The menu result is a separate model prediction based on the candidate descriptions.

## Inference

- **Point counts.** Extract the category names from the zero option. For example, a fish and seahorses menu becomes two independent questions, “How many fish are in the image?” and “How many seahorses are in the image?” A shelf menu becomes “How many books are on the shelf?” Other examples preserve “grains of rice” and “cinnamon sticks.” The model receives no second category name or menu in a counting query. Count completed patch/subpatch/location triples through its end-of-points token or ordinary end of sequence. Accept an explicit zero or numerical total if needed. Some contextual questions elicit a written answer such as “The cake has three lit candles.” We recognize spelled numbers through twenty, “a single”, and “no” in a clear initial statement about the named object. This parser was added by inspecting only the model’s own unparsed text. It is shared by the original and fresh runs. Vague quantity words have no forced numerical conversion. The main run uses a maximum total sequence of 540 tokens, leaving approximately 110 generated tokens. Twenty completed triples are sufficient for the 20+ label. An unterminated sequence with fewer points and no parsed total is a failure. [Category parser](menus.py) · [AllenAI prompt templates](https://github.com/allenai/molmo2/blob/f3cb1085fbb97c4a4d7fdcadd77cf871bf37a88a/olmo/preprocessing/data_formatter.py#L302) · [Official point-count evaluation](https://github.com/allenai/molmo2/blob/f3cb1085fbb97c4a4d7fdcadd77cf871bf37a88a/olmo/eval/evaluators.py#L552)
- **Direct counts.** Append “ Answer with a single number.” to each count question and read up to four tokens. The integer is uncapped. The prompt is a separate continuation of the same image input. Direct counts and point counts can disagree. 
- **Menu choice.** Use the exact question and all its options, then append a newline and “Answer with only the option number.” Each legal numeral is a single tokenizer token. Normalize its next-token logits over just those options. This branch has no generated counts in context. All branches share only the prefix that precedes their first differing prompt token. The menu score and the response for one object have no effect on the question for another.
- **Model.** Use the public 4-bit MLX MolmoPoint-8B checkpoint pinned at revision `9bab196f867ceedecdb1eab071395bfedcd62538`, MLX-VLM 0.7.12 and an Apple M5 Max. Each full square source image is resized to 378×378 with Lanczos for single-tile inference. The task-1 implementation provides the prefill, point head and batched greedy decoder. The run uses bfloat16, a bounded MLX cache, and groups images with identical menus. After the first 26 complete images I reduced the batch from 15 to 8 and limited the memory cache to 512 MiB to address memory pressure. Small numerical differences are possible across batch shapes and precision. [Pinned checkpoint](https://huggingface.co/mlx-community/MolmoPoint-8B-4bit/tree/9bab196f867ceedecdb1eab071395bfedcd62538) · [Task-1 implementation and validation](../../specialist/README.md)
- **Retries.** Malformed primary counts below the cap receive one retry of the same category question at source resolution with four permitted tiles. Direct answers that failed to parse in four tokens receive a longer response budget at the original single-tile resolution. Both allow 128 generated tokens, and the direct retry can produce a count via a point list. Each retry is recorded with the original sequence retained. No retry depends on the actual quantity or agreement between methods. [Retry code](retry.py)

## Coverage and validation

Primary counts are available for **1122/1,133** category queries and complete for 675/686 images. Direct counts are available for **1133/1,133** queries and complete for 686/686 images. 43 counts are reported as 20+, with both categories capped in 2 comparisons. The point and direct counts agree on 654 queries after applying the same cap. The direct menu has valid predictions on all 686 images. In 686/686 the highest token in the full vocabulary is the chosen option digit. We retried 40 primary and 4 direct parses. 23 primary and 4 direct counts had clear number phrases parsed from a statement about the requested object.

For the 23-image stock sample, all 38 categories were independently queried. The production outputs agreed on 34/34 parseable stock point counts and 35/38 parseable stock direct numerals. They agreed on **22/23 menu choices**. Details include individual disagreements. These are consistency checks against the same model and prompts.

The stock generator check uses one image per distinct menu from all 23 menus, chosen by deterministic hash of ID. It processes each category and the menu independently from the original image, without shared prefixes. The stock count check uses the same single-tile image size, original library precision, a 120-token point limit and cap of 20. The direct and menu prompts each have four tokens. This assesses implementation consistency. Accuracy against people or the benchmark requires the separate evaluation. [Stock responses](reference_check.jsonl) · [Validation record](validation.json) · [Model traces](trace.jsonl.gz)

## Reproduction

Run `python3 verify.py` in this folder to verify the frozen output against its trace and validation record. Supplying `--root /path/to/amount` also checks the original manifest order, entity names, choices and aggregate image digests. The original 1024×1024 images are available through the benchmark dataset. Frozen outputs omit the images and human judgments.

For fresh inference use the [task-1 requirements](../../specialist/requirements.txt), model weights and sibling source at `research/lab-first/counting/specialist`. Keep the archive layout when running the scripts. On this host the package path is `/private/tmp/lab-first/video/.mlx`, and the default checkpoint is in `/private/tmp/lab-first/affordance/cache/molmo`. Override it with `--checkpoint` in each GPU command when needed. Model outputs checkpoint atomically after each batch, and repeating the first command resumes using its trace. Use fresh file paths for a new run.

```sh
export PYTHONPATH=.:/private/tmp/lab-first/video/.mlx
export HF_HUB_OFFLINE=1
mkdir -p /path/to/results
python3 run.py --root /path/to/amount --trace /path/to/results/trace.jsonl --output /path/to/results/molmo.jsonl
python3 retry.py --root /path/to/amount --trace /path/to/results/trace.jsonl --output /path/to/results/molmo.jsonl
python3 stock.py --root /path/to/amount --output /path/to/results/reference_check.jsonl
python3 verify.py --root /path/to/amount --folder /path/to/results
```

## Independent DALL·E 3 replication

The 120 fresh DALL·E 3 images cover the same eight single-entity menus as the original set. All 120 IDs and image-file hashes are distinct from the original 686. The model checkpoint, input processing, prompts, 20+ point cap, retry conditions, option scores and output schema are identical. Inference used the fresh manifest and its referenced images. No outcomes were inspected. All 120 rows are in manifest order. Primary point counts are available on **115/120**, direct numeric counts on **120/120** and menu choices on **120/120**. 36 point counts are capped at 20+. The two count methods agree after capping on 47/120. The point and direct retry counts were 20 and 1. A separate stock check across the eight menus agreed on 6/6 parseable point counts, 8/8 parseable direct counts and 8/8 menu choices.

Run the same commands with the source and output roots set to the fresh study folders. For archived checks, use `python3 verify.py --folder fresh --root /path/to/amount/fresh`. The original and fresh manifests use the same field names. [Predictions](fresh/molmo.jsonl) · [Validation](fresh/validation.json) · [Duplicate check](fresh/inputs_check.json)
