# Which cabinet door opens correctly?

**Artiverse demonstrates a lab need for expert motion review. The proposed one-tap hinge choice captures little of the work in this sample.** We recovered final joints and review records for a fixed sample of 96 household assets. Across 103 hinged doors, a rule using handle placement and the door’s position in its cabinet matched the approved side on all **94/94 doors with either cue**. On the eight eligible doors lacking those cues, a blinded Codex reader matched **4/8**. Six have almost perfectly mirror-symmetric leaves. Using 16 approved hinge sides for training changed held-out accuracy by **+0.45 percentage points** versus automatic training labels, with a 95% interval of **−3.89 to +4.26**. First-time human accuracy and response time on the two-animation task remain open.

## The original review

Simon Fraser University’s 3D Language and Graphics group assembled 5,402 objects across 88 categories. A category template defines possible part labels and motions. A few-shot model proposes segmentation. Geometry, contact regions, bounding boxes, collision sweeps and category-specific rules propose joints, ranges and dependencies. The team recruited 33 mostly undergraduate and graduate students within the institution. Eighteen contributed over five hours, and the four review stages totaled about 400 hours. [Artiverse, §§3–4 and Appendix B](https://arxiv.org/html/2605.24403v1)

1. Annotators corrected part segmentations in a 3D editor.
2. Experts inspected orbit videos of highlighted parts with other parts semitransparent.
3. Annotators inspected the proposed motion and completed interior. They could play the motion, change joint type, axis, pivot and limits, and edit the part hierarchy. The screenshot includes an explicit “No Correction Required” control alongside editing and submission controls.
4. Experts watched each part move in highlighted and textured videos, inspecting interiors and materials as well. A complete transcript of the worker instructions is unavailable. The paper’s interface and the public gallery serve different purposes. [Original interface, Figure 2](https://3dlg-hcvc.github.io/artiverse/visuals/pipeline.png) · [Public gallery](https://aspis.cmpt.sfu.ca/artiverse_viewer/)

**Burden and correction frequency.** For five representative objects per category, the authors timed manual annotation and compared it with logged correction times. Assisted segmentation averaged **1.5 min/object**, a 32.0% saving. Motion correction took **1.3 min/object**, a 33.5% saving, with an additional **0.8 min/object** expert pass. The authors report **50.12% of parts required no adjustment** on average. That percentage covers the part annotations and leaves the error rate for a specific hinge choice unresolved. The timings include inspection and editing across an object. [Original measurements, §4.3](https://arxiv.org/html/2605.24403v1)

**Actual model and simulator use.** The team trained FPNGroupMot on static point clouds to predict moving parts and joints. With 80/10/10 splits, training on Artiverse versus PartNet-Mobility raised the strict motion F1 on the Artiverse test from **1.2 to 10.8**. On PartNet-Mobility test that metric fell from **14.3 to 8.7**. It requires correct part, motion type, axis and origin. SINGAPO retrained on Artiverse achieved an average part overlap ratio during articulation of **0.009** versus **0.042** for Articulate-Anything on Artiverse test, with lower better. The comparison changes architecture and training data. The authors trained a policy in Genesis and show it opening a cabinet drawer. Policy success rates, the effect of individual corrections on robot behavior, and training comparisons isolating the human review step remain unreported. [Tables 3–4 and Figure 6](https://arxiv.org/html/2605.24403v1) · [Policy demonstration](https://3dlg-hcvc.github.io/artiverse/visuals/manipulation_application_cropped.mp4)

## What is publicly recoverable

The bulk Hugging Face release requires approval and original-source terms vary. Its version notes describe repairs to drawer axes, handle trees and other annotations after release. The authors separately advertise a **public interactive preview**. Normal model pages link to the segmented GLB, final articulation JSON, URDF and processing metadata. The viewer lists 5,402 objects. We used these public preview links. The institutional review workflow supports treating the published parameters as reviewed references, with uncertainty about their physical correctness. [Dataset card, versions and terms](https://huggingface.co/datasets/3dlg-hcvc/artiverse) · [Official release status](https://github.com/3dlg-hcvc/artiverse) · [Example wall cabinet](https://aspis.cmpt.sfu.ca/artiverse_viewer/#/m/wall_cabinet/3dw/1316893f333a0fb24da5feafe6f1c8fc)

We sampled 16 objects per category by hashing the public asset identifiers before reading outcomes. The six categories are wall cabinet, sink cabinet, refrigerator, room door, chest of drawers and storage chest. The sample contains **360 joints**. We recovered 96 sets of final parameters and geometry headers and 55 complete meshes under a 1.6 MB per-file cap, totaling 32.08 MB of mesh data. The archive includes public IDs, derived measurements, logs stripped of contributor identifiers, scripts and predictions. Original geometry and generated images stay in scratch under the source terms.

| Public stage | Available objects | Last recorded flags | Median stored time |
|---|---:|---|---:|
| Motion correction | 68/96 | 44/68 with `isCorrected=true` | 35 |
| Motion verification | 92/96 | 92/92 with `isCorrected=true`, 50/92 with `required_postcorrection=true` | 55 |

The raw time field has no unit documented in the preview. The published minutes per object are the interpretable timing measure. We inspected the first 32 KiB of the linked metadata and, for missing correction sections, the last 32 KiB. Missing fields can reflect the bounded read or an absent stage. Some complete files lack the stage. The verification field comes from the public model detail. Among 68 with both logs, 8 have an initial false correction flag followed by a true post-correction requirement. Repeated exports commonly repeat timing values, so the unit is the object and we use the last entry. The flags cover the whole object, including other parts. After removing identity and export fields, the 176 observed motion-correction entries contain only time and a correction flag, and the 136 verification entries add a post-correction flag. **The initial joint parameters and individual edits are unavailable in these histories.** The paper’s automatic versus corrected joints cannot be replayed from them.

## Reconstructing the one-tap choice

The participant would see the same blue door on the left and right, with the hinge on opposite edges. The prompt is “Which animation shows the blue door opening around its intended hinge? Choose A or B.” Both options rotate outward through 45°. Each 1.86-second looping animation has a companion sheet with closed, halfway and open poses. This is a new synthetic comparison generated from a real segmented asset. The original reviewers could edit a proposed motion freely. The correct edge in the reconstruction comes from the published axis and pivot.

**Type is largely determined at the preceding stage.** Given the verified semantic part names available to the lab before motion review, a rule assigning rotation to doors and lids and sliding to drawers matches **207/211** joints. All 88 drawers slide, 16 lids rotate, and 103/107 doors rotate. Four doors slide. Hinge side remains a separate choice.

We generated both candidate pivots from the leaf’s static bounds, after composing glTF node transforms and using the part IDs in `extras.id`. The longest horizontal dimension defines the two edges, and the nearer exterior side determines the opening direction. The reference axis is hidden until scoring. All 103 revolute doors in 61 assets have near-vertical axes. The rule picks the side opposite a nearby off-center handle, otherwise the outer edge if the leaf is off-center in the cabinet, and defaults to the low coordinate on a tie. It uses the already segmented parts. The renderer moves attached parts using the published hierarchy. Candidates share the same rendering and their A/B placement is randomized by item hash.

| Question | Result |
|---|---:|
| Correct nearest edge, all 103 leaves | 97/103 |
| Correct nearest edge with a handle cue / outer-edge cue | 74/74 and 20/20 |
| Correct nearest edge using the outer-edge rule alone | 70/103 |
| No informative cue, default edge | 3/9 |
| One of the two candidates within 10% of leaf width of the reference axis and within the published angular range | 95/103 |
| Rule on those 95 eligible hinges | 90/95 |
| Rule on eligible hinges with a cue / without a cue | 87/87 and 3/8 |

Five excluded cases fail the pivot tolerance, two fail the signed swing range, and one fails both. Eligibility uses the final joint as a retrospective reference. At 5% and 15% width tolerances the rule scores 82/87 and 93/98 eligible cases respectively. The nearest-edge rule makes all six errors on assets flagged for post-correction. Their flags give no indication of which joint or property required repair. The rule is a control for a lab with segmented geometry. Human readers of the synthetic task see the two projected motions.

**Blinded model choices.** Of 59 renderable pairs from 39 assets, 53 across 34 assets meet the range and pivot test. The independent Codex reader judged all 59 cases blind to the keys. Qwen3.5-9B saw each sheet twice with reversed options and its A/B probabilities averaged. On eligible cases the geometry rule scored **48/53**, Codex **49/53** and Qwen **22/53**. On the 45 eligible cases with a geometric cue, both geometry and Codex got **45/45**. On the eight eligible cases without one, they got **3/8 and 4/8**, and Qwen got **2/8**. These are comparisons among automated methods. Accuracy and response time for new human readers remain unmeasured.

**Where the uncertainty comes from.** The eight eligible cases lacking an offset handle or panel occupy six assets. We rendered their original textured fronts and inspected the reverse of each moving assembly. For six leaves the maximum sampled distance between a reflected point and the original triangle surface is under **0.012% of panel width**. We reflected 2,048 area-weighted surface samples and up to 4,096 unique vertices about the leaf’s central vertical plane. This measures the leaf’s geometry. Surroundings, attached hardware and textures can carry further cues. The remaining two leaves belong to one fridge, A045, with a width asymmetry around 5.56%. Codex reported a cue and chose the opposite of the reference on both. Two plain stacked refrigerators, A045 and A057, have opposite assigned hinges. Their geometry and textures differ. The data suggest ambiguity among the residual cases and leave human agreement open. [Symmetry measurements](symmetry.json)

**Small-label training.** We sampled one eligible hinge from each of 16 distinct training objects, fit a ridge classifier on signed handle/hinge/outer-edge features, category and the cue-based prediction, and evaluated on a held-out asset repository. We repeated this 100 times per repository over six sources and 95 eligible doors in 55 objects. The two models use identical inputs and training objects. With approved sides as labels, accuracy was **95.31%**. With geometry-generated labels it was **94.85%**. The difference was **+0.45 points [−3.89, +4.26]**, paired bootstrap over 55 objects, conditional on the split and sampled training sets. The direct rule was **94.74%**. This tests the value of final reference labels for a small selector across sources. The learner is limited, and an approved side may itself follow the automatic proposal. The result leaves a material benefit unresolved. [Full results](results.json)

The strongest next evidence would be an original proposal and its edited joint, accompanied by a reason for the edit and enough of the object visible to judge it. Where the true hinge is underdetermined, independent reviewers need a “both plausible” option. A test on the residual cases should measure agreement with each other, agreement with the asset author, and whether choosing a different joint improves simulated manipulation.

## Files and reproduction

The temporary **assets.json** indexes the 96 items with final joints, flags, links and local mesh paths. In **packet/public/** the manifest indexes J001–J059 GIFs and three-frame PNGs. **packet/key.json** maps each item to its nearest reference side and a separate range-and-pivot validity flag. In **.work/models/A001/** through **A096/** are the redacted model pages, static geometry headers and small GLBs. The public viewer key for each asset is in roster.json in ID order. Append a key to the viewer’s `#/m/` route to inspect it.

We regenerated the 59 animations, 59 three-frame sheets, Qwen predictions, symmetry audit, snapshot and aggregate results from the cached public assets in a second directory. Every file matched byte for byte. All GIFs have 16 frames and a 1.86-second loop.

For a download-free replay, run `PYTHONPATH=. python3 evaluate.py` from a scratch copy of this folder. Inputs are `snapshot.json.gz` with derived features, review flags and keys, and the saved Qwen and Codex predictions. We used Python 3.12, NumPy 2.3.5, SciPy 1.18.1, requests 2.33.0 and Pillow 12.3.0. For a fresh subset, the script follows the public preview links in the fixed roster, fetching only metadata prefixes/suffixes and glTF headers unless asked for meshes. The preview is mutable. Mesh SHA-256 values are in mesh_hashes.json. The geometry run works with headers alone, and the renderer requires full meshes. Set STUDY_BROWSER to a Chromium executable. We used Node 22.15.1 and Chrome for Testing 151.0.7922.34. The browser serves only local assets.

```sh
export PYTHONPATH=.
python3 fetch.py --meshes
python3 geometry.py
npm install --prefix .work/modules --ignore-scripts --no-audit --no-fund playwright-core@1.58.2 three@0.180.0
export NODE_PATH=.work/modules/node_modules
node render.cjs
node render.cjs --texture
python3 packet.py
python3 evaluate.py --snapshot
# Optional symmetry audit with trimesh 5.2.1 and rtree 1.4.1.
python3 symmetry.py
```

For fresh Qwen inference, run `python3 vlm.py /path/to/qwen` in a scratch copy with an empty qwen.jsonl. The script resumes by trial ID. We used MLX-VLM 0.7.12, MLX 0.32.4 and the pinned 4-bit model on Apple Silicon. The Codex reader is a single recorded blinded model judgment per item, with the chosen letter, estimated probability of A and presence of a visible cue. [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [Pinned checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)
