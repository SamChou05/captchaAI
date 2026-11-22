# Can 512 human counts train a better standalone visual counter?

A person sees an image and a question such as “How many dogs are in the image?” The number requested by the image generator stays hidden. Google DeepMind previously used paid responses to train PaLiGemma. We tested the additional value of a human answer when a lab can obtain a count from a strong automated teacher. Each training run used the same 512 images across supervision sources. At inference the student reads only the picture and question. [Google training result](https://arxiv.org/html/2406.14774v2#A4.T13), [earlier count study](../transfer/)

**Human answers improved the pretrained 3B model. The capable teacher produced a comparable student.** On 409 high-agreement Muse-B images judged by held-out workers, accuracy rose from 71.64% to 78.73% with human supervision (+7.09 percentage points, 95% interval +2.74 to +13.94). Training on the same images with soft model answers reached 79.83%. The human minus teacher difference was −1.10 points [−3.13, +1.13]. On a second 640-image numeric test, the difference was −0.93 points [−4.68, +2.69].

| Student supervision | Agreement with a held-out person | High-consensus accuracy | Best-of-five target match | Top 40% target match |
| --- | ---: | ---: | ---: | ---: |
| Zero-shot | 63.04% | 71.64% | 58.75% | 84.95% |
| Intended number in the generation prompt | 54.58% | 63.78% | 57.16% | 80.54% |
| One human response per image | 68.39% | 78.73% | 58.14% | 85.64% |
| Soft automated teacher | 68.84% | 79.83% | 57.65% | 84.88% |
| Hard answer from that teacher | 68.77% | 79.43% | 58.43% | 85.79% |
| Codex count | 67.35% | 78.03% | 58.65% | 85.32% |
| Soft teacher with 64 targeted human reviews | 67.93% | 78.36% | 58.05% | 86.36% |

The first two columns measure the student's answer to the visible-count question. The last two use its probability of the intended number to select generated images. Best-of-five picks one output for each prompt. The top 40% are the 256 most promising outputs across all 640 images. Both columns score the fraction of eligible human votes reporting the exact requested number, giving each image equal weight. The teacher itself reached 94.13% high-consensus accuracy. These results concern an adapted vision-language model and decisions made with it. Effects on image-generator weights remain open.

## Could people correct the teacher on difficult cases?

Within each training draw we identified the 64 most uncertain teacher predictions by entropy, then substituted one human count where that person gave an unambiguous answer. On average 54 of the 64 yielded a definite count. Among those, 58% differed from the teacher’s top answer, compared with 19% of definite responses across the 512 items. The other images retained their soft teacher labels. We measured Brier error for the probability that a human would find the intended number. Smaller values indicate better probability estimates.

| Test | Images | Soft teacher student | With 64 targeted human answers | Change, 95% interval |
| --- | ---: | ---: | ---: | --- |
| Original Muse-B | 640 | 0.0999 | 0.0936 | −0.0063 [−0.0107, −0.0012] |
| New Imagen-C and Muse-A numeric questions | 640 | 0.0980 | 0.0995 | +0.0015 [−0.0029, +0.0092] |
| EvalMuse human numeral judgments | 104 | 0.1637 | 0.1623 | −0.0013 [−0.0063, +0.0025] |

On the original test, human corrections also beat replacing the same 64 labels with hard teacher counts, Codex counts, or human counts shuffled among images with the same teacher prediction. The improvement did not replicate across the two external sets. For retaining the top 40%, the original gain was +1.48 points [−0.11, +2.24]. It shrank to +0.10 points on the fresh numeric set, and was −0.35 points on EvalMuse. The initial result was a secondary endpoint on a previously inspected benchmark.

## Model and supervision

- We chose the cached general-purpose Qwen2.5-VL-3B-Instruct checkpoint. Rank-four LoRA changes 84,992 parameters in its final decoder block’s attention query projection, attention output projection and feed-forward down projection. The training objective is cross-entropy over the original output head’s digit logits. Responses are 0–8 and 9 for nine or more. All images are resized to 336 × 336. The vision encoder, earlier language blocks and token output head stay frozen. The final model contains the three updated native weights after merging the low-rank matrices. [Pinned 3B checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3), [LoRA method](https://arxiv.org/abs/2106.09685)
- The original split contains 635 eligible Imagen-D images and 640 Muse-B images. The test prompts, queried nouns, and scoring workers are held out. The existing worker split gives seven training IDs and fifteen scoring IDs. At least one training worker rated 611 of the training images. Each of eight paired seeds selects 512 distinct items from this pool and one eligible response per item. The primary human arm uses the original typed integer or high-count answer. A range functions as an abstention and still counts toward the budget, leaving 484–495 definite labels per draw. A sensitivity using the published midpoint normalization reached 78.85% high-consensus accuracy. In the test, 83 of 2,100 eligible votes are non-exact. A high-consensus case requires at least three eligible people and at least 80% reporting the same definite bucket. [Frozen original records](../transfer/cases.npz), [public annotations](https://github.com/google-deepmind/geckonum_benchmark_t2i/tree/c28e751a11f8b0b5f7f84433cce114749f63df9f)
- The teacher averages Qwen3.5-9B count probabilities, a MolmoPoint numeric answer and a Codex count. A second version adjusts the probability of zero using the separate presence estimate, preserving the relative probabilities of nonzero counts. The target is the mean of the original and adjusted versions. Hard teacher and Codex controls use one count each. Intended metadata supplies the number in the generator request. All training arms use the same initial weights, cases, prompt-group validation partition, optimizer and batch order per draw. [Teacher definition](../keys/active.py), [presence scores](../keys/presence_binary.jsonl)
- We split one fifth of the draw’s prompt groups into validation, containing 99–110 of the 512 images. Each arm chooses the epoch with minimum validation loss for its own supervision source, including epoch zero. We refit on the whole draw. The optimizer is AdamW with learning rate 0.0003, weight decay 0.01, batch size 32 and gradient clipping at 1. Validation initially favored the eight-epoch limit, so we extended the limit to 24 epochs with patience five before inspecting student test outcomes. Seeds are 51001–51008. We average metrics across the eight students. Paired percentile intervals use 2,000 bootstrap samples by queried noun for GeckoNum and prompt for EvalMuse, conditional on the fitted students. Each replicate recomputes the top-40% cutoff. [Validation traces](validation.json.gz)
- The previously inspected Muse-B cases supported earlier studies. Both replication inventories were frozen following the original student result and scored with the same saved weights. For the fresh numeric test, we used 64 new semantic prompts, each with five outputs from Imagen-C and five from Muse-A. We excluded all training nouns, prior prompt meanings and the seven training workers. The test covers 17 queried nouns. There are 390 high-consensus items. The human student achieves 71.31%, the automatic student 72.24% and zero-shot 68.72%. Prompts include 40 simple counts, 12 color counts and 12 two-color counts. These are new cases within the 2024 benchmark. The public benchmarks' exposure to foundation-model pretraining is unknown.
- EvalMuse is an independent annotation protocol. We took 104 images with literal numeric clauses naming concrete objects in synthetic prompts from Dreamina v2.0 Pro, Midjourney v6.1, Kolors, SD3 and HunyuanDiT. Selection used the prompt and availability of a count element. There are 39 prompts, 35 nouns outside training and 372 human votes. Raters saw the prompt and marked whether its numeral matched. The student saw a reconstructed count question with the intended number hidden. We can score the probability of meeting that number. The actual count of a failed generation is unknown. The source comes from the AAAI 2026 benchmark’s training release. [EvalMuse paper](https://arxiv.org/html/2412.18150v1), [pinned data](https://huggingface.co/datasets/DY-Evalab/EvalMuse/tree/fd2087b4bde6486ee1358a4ee546e3ee6c1860a6)

## Try the standalone student

Run from this directory with the local 3B checkpoint. The weights are subject to the Qwen Research License for non-commercial research. The two supplied adapters are from the first predetermined draw. The command merges the selected adapter into the model and returns its predicted count and ten probabilities for the image and question. [License](adapters/LICENSE), [notice](adapters/Notice)

```sh
export COUNT_STUDENT_WEIGHTS=/private/tmp/lab-first/humor/qwen
python predict.py adapters/human.safetensors /path/to/image.png "How many cups are in the image?"
```

## Reproduce

Run `python evaluate.py` with NumPy and SciPy to replay the [results](results.json) from the compact predictions. The NPZ files store the selected count and probability of the intended count for each arm, draw and image. The external case list includes questions, source paths, votes and image hashes. The archived code reproduced the first human and teacher fits exactly, including selected epochs and all test probabilities.

The offline training and merged-model verification used PyTorch 2.15.0 on Apple MPS, Transformers 4.57.6, Pillow and safetensors. The frozen prefix took 144 seconds to encode 1,275 original cases. Caching its last-block attention keys and values, final-token input and rotary positions lets all training arms reuse the same image features. Keys and values depend on frozen weights. We checked full inference from the original images and questions after merging the adapters. For seed 51001, the top count matched the cached calculation on 640/640 human, 637/640 teacher and 639/640 Codex-trained predictions. Mean absolute probability differences were below 0.00018 for each. FP16 computation and merging introduce small numerical differences. [Full inference check](full_verification.json)

Use a fresh working directory for training. `COUNT_IMAGE_ROOT` can point to the existing GeckoNum image directory. With the original assets available, begin at `encode.py`. The optional downloader requires Requests and retrieves only the named images. The EvalMuse ranges fetch 176.6 MB of selected files from a 54 GB archive. Its hashes and the fresh GeckoNum image hashes are checked. `pack.py` updates the compact prediction archives beside the script.

```sh
STUDENT=/path/to/research/lab-first/counting/student
export COUNT_IMAGE_ROOT="$PWD"
export COUNT_STUDENT_WEIGHTS=/path/to/Qwen2.5-VL-3B-Instruct
python "$STUDENT/download.py" original
python "$STUDENT/encode.py"
python "$STUDENT/train.py"
python "$STUDENT/verify_full.py"
python "$STUDENT/download.py" fresh
python "$STUDENT/download.py" eval
python "$STUDENT/external_predict.py" fresh
python "$STUDENT/external_predict.py" eval
python "$STUDENT/pack.py"
python "$STUDENT/evaluate.py"
```

GeckoNum material is by the authors of *Evaluating Numerical Reasoning in Text-to-Image Models*, licensed CC BY 4.0. EvalMuse records come from the authors’ public release. The supplied evaluation metadata are selected and reformatted subsets. [GeckoNum terms](https://github.com/google-deepmind/geckonum_benchmark_t2i#license-and-disclaimer), [EvalMuse terms](https://huggingface.co/datasets/DY-Evalab/EvalMuse)
