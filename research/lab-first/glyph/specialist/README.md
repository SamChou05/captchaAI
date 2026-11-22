# Frozen TextVerifier on TextRenderBench-ZH

On the public benchmark, the released Stage 3 model detected **523 of 608** labeled errors and flagged **108 of 6,519** labeled correct glyphs. Precision was **82.88%**, recall **86.02%**, F1 **0.84423** and false-positive rate **1.66%**. This uses the published weights, ten visual prototypes per character and the shipped threshold **0.02152947708964348**, without fitting on benchmark labels. All 7,127 rows enter the confusion matrix. [Author code](https://github.com/ATH-MaaS/TextVerifier/tree/b5df1bfe798a525b2b6ec1f948013abf99152b5c) · [Model](https://huggingface.co/ATH-MaaS/TextVerifier-CJK-CLIP/tree/adc233a117cbb039842b245b5acf84e0143a5f11) · [Benchmark](https://huggingface.co/datasets/ATH-MaaS/TextRenderBench-ZH/tree/13c361bae82aaf824d0b035aaf3e316b06d3e972)

| Evaluation population | Images | Glyphs | Errors | TP | FP | FN | TN | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Public release, local float32 | 299 | 7,127 | 608 | 523 | 108 | 85 | 6,411 | 0.84423 |
| Paper Table 1 | 308 | 7,358 | 642 | 551 | 113 | 91 | 6,603 | 0.844 |

The public labels reference **281** of the 299 images and **1,450** distinct characters. Eighteen images have no annotated glyphs. Image 065, for example, includes rotated Chinese text. An empty annotation list leaves image correctness unknown. The 281 annotated images contain 1–170 crops each (median 19), and 178 have at least one marked error. Two characters are outside the prototype bank, 鰕 (018-0009) and 潎 (081-0017). Both are labeled erroneous. The original evaluator gives these a null score, records an unsupported flag and includes them as predicted normal. The other 7,125 crops have valid scores. The paper and public card give different denominators, with no published row-level mapping between versions. [Dataset card](https://huggingface.co/datasets/ATH-MaaS/TextRenderBench-ZH) · [Paper §4.1 and Table 1](https://arxiv.org/html/2610.19551v1#S4) · [Evaluation code](https://github.com/ATH-MaaS/TextVerifier/blob/b5df1bfe798a525b2b6ec1f948013abf99152b5c/textverifier/evaluate.py)

## What the human label means

The Alibaba Group and Peking University team first used CRAFT for box proposals and PP-OCRv6 for character identity. People reviewed the box, confirmed the identity and judged structural correctness. Errors include missing, extra, fused, misplaced or broken strokes or components. Variation in typeface and calligraphy is allowed. Selection through the detector and recognizer can omit characters and influence the proposed identity. Evaluation is conditional on a supplied box and intended character. The release contains a single final Boolean per crop, with anonymous source IDs. It provides no independent votes, annotator IDs, agreement, response times, original generation prompts or generator identities. The authors designate the release evaluation-only. A new visitor's reliability and the benefit of a single tap require independent responses. [Annotation protocol, Appendix E](https://arxiv.org/html/2610.19551v1#A5) · [Fields and intended use](https://huggingface.co/datasets/ATH-MaaS/TextRenderBench-ZH)

The authors trained the specialist on automatically gathered crop–identity pairs, synthetic structural corruptions and earlier/later outputs from an inpainting model. They set the threshold at the 90th percentile of scores on normal training examples. Appendix C sweeps the number of prototypes on the gold benchmark and reports that ten has the highest F1. On the larger paper set, the best threshold for OCR confidence attained F1 0.526, Gemini 3.7 Flash 0.329, TextPecker 0.590 and TextVerifier 0.844. The paper’s Qwen-Image post-training experiment increased glyph accuracy on oneID-ZH from 0.812 to 0.915 using the combined verifier and edit-distance reward, versus 0.822 using edit distance alone. **TextVerifier itself graded the glyph accuracy.** The experiment establishes use of an automatic reward. The human labels support evaluation of the verifier. The incremental effect of human labels on generator quality remains unmeasured. [Paper §§3–4, Tables 1, 4, 5 and 7](https://arxiv.org/html/2610.19551v1)

## Outputs

The [working cache](/private/tmp/lab-first/glyph/specialist/STATUS.md) contains the source, models, original PNGs, 7,127 RGB crops and row-aligned outputs. Join by `sample_id` or confirm the IDs before indexing. All image and crop paths are relative to the cache.

- `manifest.jsonl` preserves all original fields in Parquet order and adds the zero-based row number and crop path. `annotations.jsonl` and `stats.json` follow the upstream CLI schema.
- `scores.jsonl` contains `row`, `sample_id`, `image_id`, `char`, `covered`, `error_score`, `threshold` and `pred_render_error`. The score is one minus maximum cosine similarity to the target’s ten prototypes. A score strictly above the threshold predicts an error. Scores are distances, with no probability calibration.
- `embeddings.npz` contains `sample_id`, `image_embedding`, `target_embedding`, `nearest_prototype_embedding`, `prototype_similarities`, `nearest_prototype_index`, `covered` and `target_available`. All three embeddings are unit-normalized float32 arrays of shape (7127, 1024). Similarities have shape (7127, 10). Uncovered rows have NaN prototype values and index −1. Both encoders produce vectors on all rows. `visual.npz` is available earlier in the run with the visual fields.
- `metrics.json` and `validation.json` give confusion counts, integrity checks and checksums. `official/fp32.jsonl` is the unmodified upstream evaluator’s output on CPU.

The official decision uses visual prototypes exclusively. For the auxiliary target embedding we reconstructed the IDS tokenizer from the shipped word list and whitespace-separated decompositions. We prepended [CLS], appended [SEP] and padded to length 30, consistent with the text encoder and the test call in the model code. The referenced tokenizer helper is absent from the release. All 1,450 distinct targets fit this sequence format with known tokens. 士 and 土 share one decomposition. As a label-free consistency check, 1,441 of 1,448 covered target vectors retrieved their character's own centroid first among 8,189 visual prototype centroids. All retrieved it in the top two. This verifies alignment and leaves exact upstream tokenizer parity unconfirmed. [Dictionary loader](https://github.com/ATH-MaaS/TextVerifier/blob/b5df1bfe798a525b2b6ec1f948013abf99152b5c/textverifier/ids_dictionary.py) · [Text encoder and test call](https://github.com/ATH-MaaS/TextVerifier/blob/b5df1bfe798a525b2b6ec1f948013abf99152b5c/textverifier/model.py)

## Reproduction

The authors’ unmodified float32 CPU evaluator agreed with all 7,127 exported decisions. Across the 7,125 supported scores, the mean absolute difference was 8.03 × 10⁻⁸ and the maximum was 1.09 × 10⁻⁵. The materialized manifest and all 7,127 crop PNGs reproduced byte-for-byte. All original source bytes and crop pixels matched the Parquet records and official rectangles.

Use Python 3.11+, PyArrow, Pillow, NumPy, PyTorch, torchvision, timm and Transformers. We used Python 3.12, PyTorch 2.15.0, torchvision 0.29.2, timm 1.0.31 and Transformers 5.23.0. `fetch.py` verifies SHA-256 for the pinned GitHub archive, benchmark Parquet files and both model assets. It reuses verified local files. Fresh downloads total about 3.18 GB. Set `GLYPH_CACHE` to the desired external directory. Run these commands from this folder.

```sh
export GLYPH_CACHE=/private/tmp/lab-first/glyph/specialist
python3 fetch.py
python3 prepare.py
python3 encode.py --device mps --batch 64
python3 validate.py --official
```

Use `--device cpu` or `--device cuda` as applicable. The exported model uses float32 with the released preprocessing and normalizations. We extracted image features on Apple MPS and computed prototype similarities and text embeddings on CPU. The original crop rule uses `int(x0), int(y0), int(round(x1)), int(round(y1))`. One crop (002-0001) extends one pixel above the source after rounding. We preserve PIL’s padding for exact parity. The script calls the authors' RGB crop and 128×128 resize with channel normalization, and it loads weights strictly. `validate.py --official` invokes the upstream integrity checker and CPU evaluator, checks the original source bytes and every crop pixel, verifies vector norms and reconstitutes the scores and predictions. The use of float32 follows the upstream evaluator’s default. The paper’s latency measurement uses bfloat16 on H800 GPUs.
