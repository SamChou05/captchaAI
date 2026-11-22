# Tap the tip of the spout

**Drop the two-tap verification game.** On 75 pairs of teapot views with the spout visible in both, a correspondence model that never received the question passed the geometric check **75/75**. It produced **zero usable spout labels**. Even a 6.2-pixel tolerance accepted every pair. Consistency checks whether the taps could indicate the same surface point. A lab needs evidence that the point indicates the requested part.

**The annotation has a real training use.** Projecting five curated spout landmarks into 120 views improved a detector from **88 to 95 of 114 external photos** compared with training on one view per landmark. Automatic labels from an aligned mesh collection reached **91/114**, with a human-label gain of **3.5 percentage points [−0.9, 8.8]**. Combining each probe with a direct pointing model gave identical success on **103/114**. The case for paying visitors depends on demonstrable gains on shapes where semantics resist both direct pointing and geometric priors.

## What real labs collect

- MIT's kPAM team labeled semantic points on reconstructed meshes, projected them into camera images and trained a keypoint detector for category-level manipulation of mugs and shoes. They report over 100,000 labeled images from a few hours of manual annotation. Google KeyPose selected six views of a transparent object, collected 2D marks, triangulated, and rejected scans with excessive reprojection error. The resulting projections trained a stereo keypoint model. For one mug the authors measured mean reprojection RMSE of 2.28 pixels across scans. Each workflow supplies a concrete use for a semantic mark in addition to the known camera and shape. [kPAM, Appendix B](https://arxiv.org/pdf/1903.06684#page=19), [KeyPose, Appendix C.4](https://arxiv.org/pdf/1912.02805)
- HouseCorr3D had two trained people independently mark corresponding landmarks on household meshes. A joint review used 5% of the mesh diagonal as a proximity threshold. Its 2,329 final points required about 65 hours across both annotators and projected into 178k images for a test benchmark. Our experiment repurposes five of those points to train a detector and tests on a separate source. [HouseCorr3D, Sections 3 and F](https://arxiv.org/html/2605.28257v1), [dataset](https://huggingface.co/datasets/GenIntelLab/HouseCorr3D/tree/28ee7fb3bbfcb989d56a8b59a9bbc01b83cd5185)
- SOCO explicitly names the landmark `spout_center`. Three qualified workers labeled each man-made object image, followed by outlier removal, a median and manual verification. Across its annotation study the median point standard deviation was 0.85% of maximum image dimension. Manual verification made corrections larger than the 5% tolerance on 6.8% of annotations. These are study-wide statistics. The public records give final coordinates. KeypointNet also publishes aggregates, and its workers chose which landmarks to mark. We chose the two datasets with corresponding spout locations. [SOCO, Section 3](https://arxiv.org/html/2605.31597v1), [taxonomy](https://huggingface.co/datasets/GenIntelLab/SOCO/blob/main/Metadata/keypoint_taxonomy.json), [KeypointNet protocol](https://arxiv.org/pdf/2002.12687), [release schema](https://github.com/qq456cvb/KeypointNet)

**Human performance on these trials remains open.** The two releases preserve curated landmarks. Individual first attempts, time, uncertainty and skips on the paired images are unavailable. Matching the exact projections tests the renderer and the verifier. A consented pilot would collect one or two taps, timing, unsure and skip on the same previously unseen shapes for people and models, with an independent semantic reference. A person assigned one pair per shape would avoid learning the answer from repeated views. Robot policy gains also remain open.

## Can geometry verify a named part?

We inspected the thirteen valid keypoints on each of the five HouseCorr3D teapot meshes. Index 5 marks the outer lip of the spout. The release supplies consistent indices, and we assigned the wording by inspecting their locations. The set includes two tall pitchers with short pour lips. Each asset has 24 random-phase yaw views with independent elevation (5–25°), roll (±8°) and centering offsets. We paired each view with the one 60° later. Of 120 ordered pairs, **75** have the target visible in both, with 8, 14, 24, 5 and 24 pairs from the five shapes. That filtering uses the curated point and favors trials the visitor could answer. These are correlated views of five shapes. The supplied low-resolution meshes have some missing geometry.

The verifier searches the visible surface samples from both depth maps. For each sample visible from both cameras it measures the larger of the two screen distances to the taps. The best sample supplies the 3D label. Visibility allows a 2-pixel neighborhood and 2% of the mesh diagonal in depth. The main acceptance radius is 5% of the 310-pixel displayed object length, or 15.5 pixels per tap. A useful label must also land within 5% of the 3D bounding-box diagonal of the curated lip. Automation receives RGB only. The automatic checks below use our own offline rendered images.

| Two-tap method, 75 visible pairs | Pass at 6.2 px | Pass at 15.5 px | Usable spout labels among 15.5 px passes |
|---|---:|---:|---:|
| Exact projections of the curated point | 75 | 75 | 75 |
| MolmoPoint prompted for the spout in each view | 28 | 37 | 32 |
| MolmoPoint spout in first view, RoMa v2 transfer | 69 | 71 | 36 |
| MolmoPoint prompted for lid in each view | 25 | 66 | 0 |
| MolmoPoint lid in first view, RoMa v2 transfer | 74 | 75 | 0 |
| RoMa v2, highest confidence foreground correspondence | 75 | 75 | 0 |
| Topmost foreground point in each view | 24 | 34 | 10 |
| Foreground centroid in each view | 0 | 0 | 0 |

RoMa's unprompted match also passed **120/120** on the unfiltered set at 6.2 pixels with zero spout labels. The subset that challenges this model on geometric acceptance is empty. On the semantic task, a single MolmoPoint tap achieved 51/93 in 2D on visible views at 5%, and the nearest front surface recovered 50/93 in 3D. Adding correspondence to a prompted first tap raised acceptance from 37 to 71 while the share of useful accepted labels fell from 32/37 to 36/71. Requiring a known semantic landmark would supply a separate check and use the very information the lab wants from the visitor. [MolmoPoint](https://arxiv.org/abs/2603.28069), [RoMa v2](https://arxiv.org/abs/2511.15706)

## Do the labels improve a detector on real objects?

We froze DINOv3 ViT-L features and trained a linear ridge heatmap (one-patch Gaussian, regularization 0.0001 times patch count) with the five rendered objects. Its highest scoring patch is the predicted point. All label sources use the same 120 images, including projections at occluded angles, except the explicit one-view control. The lab-side multiview automatic source combines all 24 MolmoPoint answers per object by a robust reprojection vote. The stronger exploratory source uses category-aligned meshes. It takes the median predicted spout direction from the other four objects and chooses the surface extremity along that direction. This uses the fact that a pouring tip is an extremity and that these assets have a common frame. It recovers all five within 1.6% of their diagonals. The per-object multiview vote recovers four and places the fifth on the opposite side.

The external test uses SOCO's 116 labeled ImageNet records for teapots, kettles and electric kettles, cropped using their object boxes. A hash audit found the same image under `kettle_25` and `teapot_1`. Reviewing pairs with perceptual hash distance ≤8 identified a product shot and its watermarked variant under `kettle_electric_29` and `kettle_electric_6`. We removed the second listed record of each pair after the initial analysis and retain all 116 results for sensitivity. The primary table uses the remaining 114 images. Source datasets differ and exact product identities are unknown. SOCO's center of the pour opening and the mesh's outer lip can differ slightly. The score is the fraction within 5% or 10% of the longer side of the original object box. The 16 hard photos are the direct MolmoPoint errors at 5%.

| Label source for training | Correct at 5% / 114 | Correct at 10% / 114 | Correct at 5% on 16 hard photos |
|---|---:|---:|---:|
| One rendered view per curated 3D point | 88.0 | 107.2 | 7.6 |
| All 24 views per curated 3D point | **95** | **111** | **10** |
| Reconstruct two exact projections of curated point, then project | 95.2 | 111.0 | 10.0 |
| Reconstruct two independent MolmoPoint taps, then project | 78.4 | 109.3 | 7.9 |
| Reconstruct MolmoPoint + RoMa taps, then project | 80.2 | 108.8 | 8.1 |
| 120 independent MolmoPoint image labels | 90 | 111 | 8 |
| Robust 24-view MolmoPoint label per asset | 87 | 108 | 9 |
| Aligned directional extremity from other assets' model labels | **91** | **111** | **10** |
| Direct MolmoPoint on external photos | **98** | **107** | — |

Fractions in the count columns average 32 draws of one doubly visible pair with predictions per mesh. The two-tap arms each use the same pair, including those failing the geometric check, to match the number of training labels. Each arm supplies one reconstructed point per object. The one-view arm uses the first of those views. The true cost of the merged human label includes two annotators and adjudication. The multiview arms use a larger automatic inference budget. Source choices and features are fixed across the matched comparisons. Test coordinates are confined to scoring.

- **Value of propagation.** The 24-view human-label probe improves by 6.1 percentage points [2.3, 10.1] over the one-view probe. With equal final label counts, curated 3D landmarks beat reconstruction from two automatic taps by 14.5 points [8.0, 21.4]. These intervals resample photos 5,000 times, conditional on the five training meshes and fixed draws.
- **Value over stronger automation.** The curated-label gain over the aligned model is 3.5 points [−0.9, 8.8] at 5%. Both probes recover exactly the same 10 of 16 hard images. Averaging either probe coordinate with the direct MolmoPoint coordinate achieves **103/114** on the same photos, versus 98/114 for direct MolmoPoint. The model blend and the geometric extremity were tested after seeing initial scores. Fresh assets are needed to assess generalization.
- **Where the model struggles.** One pitcher has zero passes from independently asked spout pairs on its 14 doubly visible trials. Substituting its curated point into the five multiview pseudo-labels changes downstream accuracy from 87 to 88/114. On the four objects with at least one passing pair, sampling accepted model pairs gives 80.3/114. Curated marks on those same four reach 91/114, and the stronger multiview pseudo-labels reach 89/114. This shows a cost of noisy accepted taps. The strongest automatic result and the geometric acceptance result each constrain the case for collecting these taps.

## Reproduction

Run `python analyze.py` with NumPy in a scratch copy to reproduce [results.json](results.json) from the saved 3D reconstructions and per-photo predictions. [Design before model scoring](PLAN.md) · [3D measurements](surface.json) · [predicted coordinates](predictions.npz) · [trial IDs and image hashes](manifest.json)

To rebuild, use a clean scratch folder with the Python scripts. Set `RASTER` to the existing [triangle intersection code](../../shared-landmark/views/depth.cpp), `BATCHER` to the [counting specialist directory](../counting/specialist), `MOLMO` to the [4-bit checkpoint](https://huggingface.co/mlx-community/MolmoPoint-8B-4bit/tree/9bab196f867ceedecdb1eab071395bfedcd62538), and `DINO` to the [DINOv3-L weights](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m) with SHA-256 `56df97c299afea2ffa1eb90f866e8a290f452e227e732fef32a9eb9e8b52027f`. Use Python 3.12, requests, PyArrow, NumPy, SciPy, Pillow, MLX-VLM 0.7.12, torch, torchvision, timm, safetensors and romav2 2.0.1. RoMa runs the authors' precise setting on the local GPU. The commands use about 32 MB of source-data ranges with weights already present. `fetch_hc.py` reads one row group from one teapot shard and prepares the local mesh cache. `fetch_soco.py` checks the annotation archive hash and each selected photo's CRC. [Pinned HouseCorr3D data](https://huggingface.co/datasets/GenIntelLab/HouseCorr3D/tree/28ee7fb3bbfcb989d56a8b59a9bbc01b83cd5185), [pinned SOCO data, CC BY 4.0](https://huggingface.co/datasets/GenIntelLab/SOCO/tree/5efa4d02c7fefc62c52bb8a6b6d567012b58ba7b)

```sh
python fetch_hc.py
python fetch_soco.py
c++ -O3 -std=c++17 -dynamiclib "$RASTER" -o depth.dylib
python scene.py
PYTHONPATH="$BATCHER:$PYTHONPATH" python point.py "$MOLMO"
python match.py
python features.py "$DINO"
python geometry.py
python train.py
python analyze.py
```

A second download and render reproduced all 236 image hashes. Rebuilding surface measurements from the frozen point and correspondence predictions reproduced the JSON byte for byte. Fitting the probes again from cached features reproduced the predictions byte for byte. Images and model weights reside in the local scratch workspace `/private/tmp/lab-first/partclick` and shared model caches.
