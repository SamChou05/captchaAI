# Can a photo model replace three new distraction judgments?

**Three recent marks helped prioritize proposed edits on photos that people had already screened for distractions, when we hid their screening marks from the model.** The stronger image model selected 40 of 80 photos with **46.26%** endorsement among independent reviewers. Adding three projected points per photo raised endorsement to **50.13%**, a gain of **3.87 percentage points [0.68, 8.26]**. That is an expected **1.55 additional matches among 40 offers for 240 reviews**. The gain was **1.04 pp [−1.28, 2.16]** when the model had the screening marks and **1.03 pp [−1.39, 4.87]** on 160 photos sampled independently of human screening. One point on those 160 photos changed support from **31.71% to 31.69%**. The case for buying new marks for ordinary incoming photos remains open. [Frozen protocol](PLAN.md), [paired results](results.json), [original study](https://gfx.cs.princeton.edu/pubs/Fried_2015_FDI/index.php)

## Selecting which photos receive a suggestion

A blinded model has proposed one point per photo. The app offers its suggestion on the half of photos with the highest predicted support. We measure the expected percentage of independent viewers whose unprompted painted mask includes the proposed point, averaging photos equally. The model receives the same historical training masks and image features in all three columns. A projected point is the deepest interior location in the largest component of a reviewer's final painted region. A blank response supplies an explicit empty signal. The projection approximates an unprompted tap. The original interface collected brush marks. [Task and measurements](../README.md), [projection](../marks.py), [point validation](../point-proxy/README.md)

| Photos | Image specialist | +1 point | +3 points | Three minus specialist, pp [95% interval] |
|---|---:|---:|---:|---:|
| Human-screened, early marks hidden, 80 | 46.26% | 47.41% | 50.13% | +3.87 [0.68, 8.26] |
| Same 80, early marks available | 51.29% | 52.04% | 52.33% | +1.04 [−1.28, 2.16] |
| Below screening cutoff, 80 | 17.23% | 16.38% | 16.54% | −0.69 [−2.93, 2.16] |
| Sampled independently of screening, 160 | 31.71% | 31.69% | 32.74% | +1.03 [−1.39, 4.87] |
| Previously unused 74 of the 160 | 20.41% | 20.22% | 19.62% | −0.79 [−2.19, 2.29] |
| Original model’s top 80 of the 160 | 35.81% | 35.06% | 35.18% | −0.64 [−4.60, 5.41] |

On screened photos with early marks hidden, the original automatic blend yielded **44.51%**, the new specialist **46.26%**, and an equal blend of the specialist and the direct Codex forecast **46.04%**. Three points raised support by **2.81 pp [0.73, 5.33]** over knowing only whether those same three people marked anything. This isolates the location information. The one-point improvement over the specialist was **1.15 pp [−0.72, 4.65]**. The three-point effect against the alternative 46.04% blend was **4.09 pp [−0.41, 9.15]**. With both models blended with the direct Codex estimate, the change was **+2.44 pp [−0.44, 5.70]**. The interval depends on which automatic reference makes the original offers.

Giving the model the existing early marks alone takes it above the three-point result with those marks hidden. Among the 160 independently sampled photos, the original blend achieved **30.46%**. The unblended specialist's **31.71%** is the best automatic point estimate for this cohort in the comparison. A model-only prescreen using that original blend selected 80 of the 160. In the last row above, the specialist and its assisted variants each rerank those 80 and pick 40. The 74 previously unused photos exclude overlap with both earlier studies and are a selected subset of the 160. The below-cutoff cohort was selected using responses from the same wave that supplies its outcomes. It tests the decision in a group with a high chance of leaving the image alone. [Cohort design](../confirm/PLAN.md), [independent sampling](../unselected/PLAN.md)

## Offering an edit or leaving the photo alone

Without an offer quota, propose the marked edit if predicted endorsement exceeds predicted blank rate. A proposal matches a person whose mark covers the point. Leaving the photo alone matches a person whose mask is empty. A viewer who marks somewhere else can disagree with both actions.

| Photos | Image specialist | +1 point | +3 points | Always leave alone |
|---|---:|---:|---:|---:|
| Screened, early marks hidden | 43.57% | 45.07% | 46.84% | 36.14% |
| Screened, early marks available | 48.23% | 47.81% | 48.31% | 36.14% |
| Below cutoff | 53.41% | 57.60% | 59.29% | 63.58% |
| Independently sampled | 51.16% | 51.30% | 51.12% | 52.74% |

The strongest automatic no-quota policy on screened photos with marks hidden was the specialist–Codex blend at **45.85%**. The three-point specialist gained **0.99 pp [−3.22, 5.40]** against it. On independently sampled photos the three-point result was **−0.04 pp [−2.20, 2.32]** against the same specialist and **−1.63 pp [−6.11, 3.11]** against always leaving the image alone. Actual user acceptance of a rendered edit, cold first-tap ease and verification require prospective measurements. [Full baselines and contrasts](results.json)

## What the specialist knows

The model uses **DINOv3 ViT-L/16** features from the unmarked photo, an automatic SAM2 region crop, the tokens inside that region and a local neighborhood at the proposed point. Kernel ridge predicts endorsement and blank rates from these embeddings. A second ridge model learns a spatial probability map from historical painted masks, using 128 fixed random projections of patch features plus coordinates and whole-image similarity. Its predictions at the proposal, across its region, at the strongest point and across the image join the kernel predictions and geometry in the original compact model. The compact model also gets Codex confidence and Qwen forecasts. The optional direct Codex blend has a fixed weight of one half. The assisted models use the very same image forecasts plus the mean blank, proximity and same-region signals from sampled new reviewers. [Checkpoint](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m/tree/3653d393df9fd16a9c1bae8a6c5a514f683b70ce), [DINOv3 paper](https://arxiv.org/abs/2508.10104), [feature extraction](extract.py), [historical models](frozen.py)

The historical training cohort has 256 photos. For the independently sampled cohort, removing 51 overlapping photos leaves the **205** IDs approved by the audit. We verified disjoint source/test filenames and obtained a minimum difference of 14 bits on a separate 63-bit perceptual hash. Each held-out recipient panel is disjoint from the people used for both supervised training and recent reviews. Features for the second training stage are cross-fitted across five source photo folds. Each test photo gets forecasts from all permissible source photos. The 747-photo supervised model in the earlier work had access to some evaluation labels, so we extracted the features anew from pixels and automatic segments. DINOv3 is self-supervised on the LVD-1689M collection. Exact photo overlap with foundation-model pretraining is unknown. The source masks used for specialist training are auditable. Original study outcomes had been analyzed before this control was designed. The frozen specialist transferred to the unselected cohort with the same settings. [Source eligibility](../unselected/audit.json), [original scorer](../confirm/run.py)

Intervals use the original 64 reviewer draws and 1,000 paired bootstraps, reselecting the top half under resampled photos and reweighting outcome workers across all their photos. A sensitivity additionally reweights the people who supply the new marks, using the same participant weights across roles and 32 new draws of three distinct reviewers per bootstrap. The screened gain is **+3.87 pp [0.50, 9.06]**, with per-recipient-panel effects of **+1.40, +4.54 and +5.67 pp**. The independent-sample gain is **+1.03 pp [−1.50, 5.10]**. Both uncertainty calculations condition on the historical training data, study selection and available participants. Values here cover the original models and this specialist. A separate study adds more blinded reader forecasts. [Donor sensitivity](uncertainty.json)

## Reproduction and forecast format

Run in a scratch copy of this directory with the sibling and parent inputs in place. NumPy, SciPy and scikit-learn suffice for the decisions and uncertainty from the compact auxiliary scores.

```sh
export PYTHONPATH=.:..
export VECLIB_MAXIMUM_THREADS=2
python compare.py
python uncertainty.py
```

To rebuild the auxiliary forecasts, extract the original MIT photo archive as `../ALLSTIMULI/`. Set `WEIGHTS` to the DINOv3 checkpoint's `model.safetensors` file. Its verified SHA-256 is `56df97c299afea2ffa1eb90f866e8a290f452e227e732fef32a9eb9e8b52027f`. The extraction used PyTorch 2.15.0, torchvision 0.29.2, timm 1.0.31, safetensors 0.8.0 and Pillow 13.0.0 on local MPS. The fits used NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1. Run the following before the two analysis commands. The larger feature arrays stay in scratch. [MIT stimuli](https://people.csail.mit.edu/tjudd/WherePeopleLook/), [weights](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m/blob/3653d393df9fd16a9c1bae8a6c5a514f683b70ce/model.safetensors)

```sh
python extract.py "$WEIGHTS" source confirm unselected
python frozen.py confirm unselected
```

The four forecast files give `ids`, `panels`, raw kernel predictions in `image`, and the combined specialist scores in `specialist`, `spec_point1`, `spec_point3`, `spec_active1` and `spec_active3`. Axes are recipient panel, reviewer draw, photo and outcome. The last two values are support for the proposed point and blank rate, respectively. The ridge predictions are unbounded scores. Unassisted methods use a single draw and assisted methods use the same 64 reviewer samples as the original comparison. The two compact `*_scores.npz` files contain source out-of-fold and test predictions plus region geometry. A clean rebuild from the source photos, checkpoint and archived inputs reproduced every feature array, forecast and both result JSONs byte for byte. Original comparator scores matched the earlier scripts. [Screened](screened_forecasts.npz), [screened with marks](standing_forecasts.npz), [below cutoff](initial_only_forecasts.npz), [independent sample](unselected_forecasts.npz)
