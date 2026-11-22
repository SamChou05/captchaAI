# Choosing the canonical front from four views

**An existing specialist handles most familiar objects. Its uncertainty is useful for deciding which assets deserve review.** Orient Anything V2 matched the curated front on **112/122 (91.80%)** household objects and **91/121 (75.21%)** objects from 15 different categories. A confidence cutoff transferred from the first packet flagged **36/121** difficult objects, capturing **21/30** disagreements. These are decisions against an asset curator’s orientation. First-time human performance, time and agreement on those same images remain open.

## Frozen results

| Method or subset | Primary, 20 categories | Difficult, 15 different categories |
|---|---:|---:|
| V2, mass in front sector | 112/122 (91.80%) | 91/121 (75.21%) |
| 95% interval resampling categories | 86.07–97.17% | 61.47–86.78% |
| V2, excluding every UID in the V1 release | 87/96 (90.63%) | 82/108 (75.93%) |
| V2, joint assignment of quarter turns | 112/122 | 87/121 |
| V2, choose the predicted peak angle nearest zero | 93/122 | 70/121 |
| Qwen3.5-9B, four views shown together | 107/122 (87.70%) | 62/121 (51.24%) |
| V2 and Qwen agree, accuracy on that subset | 103/106 (97.17%) | 56/71 (78.87%) |

The first packet includes 6/6 correct chairs and 6/8 armchairs. In the second, the specialist gets 10/10 shoes, 9/9 teapots and 9/9 kettles, falling to 4/8 cups, 6/10 mugs, 1/6 pencils and 0/4 ladles. Several of these categories have plausible alternative fronts. The 23.97-point V2 advantage over Qwen on the second packet has a paired category-bootstrap interval of +11.11 to +36.98 points. Intervals describe variation across these selected categories and condition on the assets and source keys. Their distribution reflects the study sampling.

**Low confidence concentrated disagreements.** With the top-two front-score gap as the confidence measure, the lowest 31 margins in the first packet contain 8/10 disagreements. The highest 61 margins all agree with the key. The lower-quartile threshold from the first packet (0.037446) flags 36 objects in the second, of which 21 disagree. The other 85 retain 76 correct. The first packet’s median cutoff (0.096205) retains 59/63 correct on the second. A random 36-object review would include 8.93 disagreements in expectation. These numbers measure the opportunity for review. Realized improvement depends on whether reviewers can resolve the convention better than the model. The threshold rule was specified after primary scoring and before checking second-packet labels.

**What the reader sees.** Each object has four white-background, 384×384 orthographic renders at 10° elevation and 90° yaw intervals in shuffled order. The reference is the curated Objaverse-OA front, reconstructed from aligned assets. The source used VLM proposals and manual curation. Original annotation screens, individual choices and response times are unavailable. The 15 templates received identical independent inference. Template answers were excluded from inference for every query. Source conventions and perceptual front can differ. In F084 the model picks the view with visible fireplace flames, and the source marks a side view. In F003 the model picks the microwave’s rear and the source picks the door. Both disagreements contribute equally to the score. [Shared data](../data) · [Objaverse-OA method](https://arxiv.org/html/2506.08640v1) · [CanoVerse selection protocol](https://arxiv.org/html/2603.07144v1)

## Specialist and leakage

Orient Anything V2 takes one object image and outputs 360 azimuth scores, 180 elevation scores and 360 roll scores at 1° spacing. Azimuth zero faces the viewer. We confirmed the convention on labeled chair photographs before packet scoring. We use the authors’ white padding and 518-pixel resize, one view per sequence and two independent sequences per batch. We normalize the sigmoid azimuth responses to sum to one and select the candidate with maximum mass within ±45° of zero, splitting boundary bins evenly. The model supports multiple peaks for symmetry. Scores and margins are uncalibrated. The secondary rule marginalizes over all 24 permutations of four distinct directions, given each view’s sector masses. Neither rule uses the true permutation. Qwen sees the four original images at full pixel size in a labeled 2×2 grid and answers the same question with one letter. It uses one ordering and thinking disabled. Both models receive only image content. [V2 paper](https://arxiv.org/html/2601.05573v1) · [V2 code](https://github.com/SpatialVision/Orient-Anything-V2) · [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)

V2 trained on ImageNet3D and 600k generated assets. An annotator trained using the V1 approach supplied multi-view pseudo-labels, followed by human review of inconsistent category symmetries. **V1 trained on Objaverse.** We matched exact mesh IDs to its public render lists, which each contain 55,345 distinct IDs. The first packet has 26 matches, 23 labeled directional. The second has 13 matches, 9 labeled directional. The excluded-ID analysis above removes every match. This tests exposure to a predecessor’s released data. Exact V2 teacher membership, visually near-duplicate meshes and upstream model pretraining overlap remain unresolved. The second packet is category-disjoint from the first. V2 has broad prior category exposure. [V1 training manifests](https://huggingface.co/datasets/Viglong/Objaverse_render_random/tree/cc2cf2cb38ca869184976392115eb0196a603877/final_ans) · [V2 training protocol, §§4–5](https://arxiv.org/html/2601.05573v1)

## Published comparisons and an independent control

- The closest published choice experiment used **300 manually annotated Objaverse objects**, half with a meaningful front. Given orthogonal views and a top reference, GPT-4o achieved **87%**, reaching **92%** with symmetry cues. Gemini 1.5 Pro scored 74% and 86%. The V1 authors evaluated against their manual labels. A new reader’s probability of choosing the source label was unmeasured. [Orient Anything V1, §§6.2–6.4, Table 4](https://arxiv.org/pdf/2412.18605)
- **Ori_COCO** supplies manual eight-direction labels on segmented real photos. On 160 photos from eight household categories, our V2 run got **120/160** strictly correct, **27/27** labeled fronts and **119/133** nonfronts classified correctly as nonfront. Creating a four-choice set from one front and three same-category nonfront photos gives 90.33%, averaging over distractor combinations per positive. These are different instances. An independent September 2026 study reports **96.3% for SAM 3D** versus **86.4% for V2** on the full Ori_COCO benchmark under its native protocol, which permits symmetry-equivalent directions. SAM 3D’s published setup requires gated weights and an NVIDIA GPU with at least 32 GB VRAM. Its performance on our four renders remains open. [Ori_COCO release](https://huggingface.co/datasets/Viglong/OriAnyV2_Inference) · [Independent comparison, Table 8](https://arxiv.org/pdf/2609.33109) · [SAM 3D setup](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md)
- **SemanticOBB** is an independent direct semantic-front annotation study. Researchers selected the front face of a fitted box for 4,053 indoor objects in ScanNet++. The automated 3D+2D anchor model reached **76% within 45°** among matched detections. The input is a partial scene reconstruction. **3DSRBench** reports an independent human baseline of 97.7% on orientation questions and 55.2% for SpatialReasoner. Its broader task includes relative orientation and viewpoint reasoning. Neither result supplies human accuracy on a four-render household packet. [SemanticOBB, §§IV–VI, Table III](https://assets.pubpub.org/rx7wymom/6_SemanticOBB_Semantic_Front_E-31747928804897.pdf) · [3DSRBench, Table 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_3DSRBench_A_Comprehensive_3D_Spatial_Reasoning_Benchmark_ICCV_2025_paper.pdf)

## Reproduction

Each packet folder contains a frozen `predictions.jsonl` with zero-based `choice`, per-view `front_scores`, four-sector `quadrants`, peak angles, constrained scores and source PNG hashes. The primary and difficult folders also contain Qwen decisions, overlap audit and aggregate results. The template file contains 15 independent predictions. The models consumed each manifest’s image paths only. Specialist locks bind predictions to manifests before scoring. Qwen’s first packet was run after specialist scoring with a fixed prompt and no key input. The second packet’s predictions were complete before scoring. All 1,032 native PNG hashes were verified at freeze. The data archive losslessly recompressed the PNGs. We verified identical decoded RGB pixels for every original and archived image, with aggregate pixel digests in `validation.json`. A rerun on seven objects with permuted view order reproduced all 28 numerical front scores exactly.

Replay the aggregate results with Python 3.12 and NumPy from a scratch copy of this directory. Set `DATA` to the absolute path of the sibling `data` folder. The optional control downloads its 16 MB data archive.

```sh
export PYTHONPATH=.
python score.py "$DATA" --folder primary
python score.py "$DATA/ambiguous" --folder ambiguous --prior primary/predictions.jsonl
python control.py
python score.py
```

For fresh inference, unpack the relevant `views.zip` next to a **scratch copy** of its manifest. Set `PACKET` to that directory and use an empty output file. We used PyTorch 2.15.0, torchvision 0.29.2, einops 0.8.2, NumPy 2.3.5, SciPy 1.18.1, Pillow 13.0.0 and huggingface-hub. Model inference used BF16 on Apple MPS and took about 4.5 minutes per 122-object packet. The runner also supports float32 CPU. `fetch_model.py` obtains the pinned upstream source and 5.05 GB checkpoint and verifies their hashes. Per-candidate predictions for these specific renders were absent from the public releases. The optional overlap audit fetches 531 MB of V1 metadata. [V2 checkpoint](https://huggingface.co/Viglong/OriAnyV2_ckpt/tree/34fe2ecbdb987a0fb98437af00600f22a0fdfb99)

```sh
python fetch_model.py
export PYTHONPATH=.:.work/Orient-Anything-V2-73b11c9dc83e84daeb563d0c766831f2c66b0a18
python predict.py "$PACKET/manifest.json" --out fresh.jsonl
python freeze.py "$PACKET/manifest.json" fresh.jsonl fresh_lock.json
python audit.py "$DATA/provenance.json.gz"
# For templates use template_manifest.json. For the control use .work/coco/manifest.json.
```

For Qwen use MLX-VLM 0.7.12, MLX 0.32.4 and the [4-bit snapshot](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631). Run `python vlm.py /path/to/model "$PACKET/manifest.json"` in scratch with a fresh `qwen.jsonl`.
