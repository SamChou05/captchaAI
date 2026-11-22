# Can a person orient a 3D asset with one choice?

**A lab already used this interaction.** The CanoVerse team, including Tencent LIGHTSPEED and university researchers, gave trained annotators a category template and five candidate orientations of a new 3D asset. They chose the best match or rejected the asset. In a study with ten trained novices, the lowest-proficiency group averaged **4.0 seconds per object and 6.7° error**. At high proficiency that was 2.6 seconds and 5.9°. Across 750,000 screened assets the team retained about 320,000, discarding 51% for quality and 6% for pose. One accepted orientation gives a common coordinate system for all subsequent renders of that mesh. The original interaction includes a template, selection and quality screening. [Paper, §§3–4 and Tables 3, 5](https://arxiv.org/html/2603.07144v1) · [Released poses](https://github.com/123321456-gif/Canoverse)

**Actual generator training.** They fine-tuned TRELLIS on the same 100,000 meshes with and without the curated orientation applied. On Toys4K, the spread of angular errors (interquartile range) fell from **48.5° to 7.7°** and geometric error (Chamfer distance) from **0.227 to 0.095**. This is a controlled comparison of aligned and raw assets. To test the marginal value of individual human decisions, a stronger alternative is to align each asset with an automatic model that knows the category convention. We investigated that alternative on a smaller set. [Training setup and Table 3](https://arxiv.org/html/2603.07144v1#S4.SS2)

## What the template contributes

**The proposed tap is “Which mug faces the same way as this one?”** The visitor sees a reference mug and four views of another mug. Its aligned pose is the training label. The answer can depend on the catalog. On all ten mugs with poses from two curations, the nominal forward axes differed by roughly 90°. A vision reader choosing the front without a reference matched the Objaverse-OA direction for 4/10 mugs. With one reference mug in the desired orientation the reader matched 10/10. The result illustrates the value of showing the intended convention. The original data contain curated alignments with automated and manual stages. A curated alignment provides a training target for our study. Individual visitors’ first choices, disagreements and timing on our four-way screens require a separate study. [Objaverse-OA method](https://arxiv.org/html/2506.08640v1) · [Data and selection](../data/README.md)

On 122 familiar household meshes from 20 categories, a blinded Codex reader matched the OA front on **120/122** and Orient Anything V2 on **112/122**. We then chose a second set motivated by the paper’s reported difficulty with narrow objects and ambiguous fronts. It holds out all initial categories and includes 121 objects in 15 categories. One separate, hash-selected object per category supplies the reference template. Each screen has shuffled quarter-turn renders of an upright mesh. These four-way screens reconstruct the decision from the curated pose. The historical five candidates and raw votes are absent from the release. [Specialist benchmark](../specialist/README.md)

| How the second set is oriented | Agreement with curated direction |
| --- | ---: |
| Specialist, independent front scores | 91/121 |
| Specialist, using all four known relative rotations | 94/121 |
| Blinded Codex, directly choose the front | 92/121 |
| Blinded Codex, match a known category template (first run) | 110/121 |
| Counterbalanced reader, match the curated template | 103/121 |
| Counterbalanced reader, match the same template object turned to the specialist’s preferred view | 80/121 |

In the last two rows, the reference asset and the set of test views are identical. Two separate model readers each get the curated reference in approximately half the categories. They see the selected reference image and are blind to its source. The difference between curated and automatic reference orientations is **+19.0 points [1.5, 41.0]**. It comes entirely from four categories in which the reference directions differed (ladle, mug, pencil, toothbrush). In those 24 cases the scores were 24/24 and 1/24 respectively. The 97 cases with identical references gave 79/97 in each arm. Excluding targets sharing their template’s creator gives 95/113 vs 72/113. An incorrect reference can misdirect many decisions. The strongest automatic procedure evaluated here without a reference scored 94/121, giving a smaller curated-template advantage **+7.4 points [−11.3, 23.5]**. A simple DINOv3 matcher that aligns all four views of the target to the reference’s turntable yielded **100/121** with curated template orientations and **78/121** with automated ones. [Matched comparison](compare_templates.py)

The original protocol assumes a known category template. This is information the lab can provide once. With that convention supplied, our training comparison shows little benefit from labeling every additional object manually. The result is specific to horizontal quarter turns of known upright assets. Fine angles, vertical alignment and identifying damaged meshes are different decisions. The [fine-angle study](../fine/README.md) found a strong automatic baseline on 122 familiar objects. Data that justify a verifier would need human choices on the same screens as the model. On the 76 difficult meshes with the same directional sector in two independent curations, our first template-aware model scored 75/76 and the counterbalanced curated-template reader scored 68/76. Agreement between two curations uses expert workflows and can reflect shared priors.

## Does the source of the label improve a model on new objects?

We trained a small model on frozen DINOv3 features of four views per asset. One front label determines the relative directions of the three other views, so 64 asset labels give 256 training images. Each training draw uses exactly the same 64 assets for the human-curated and automated arms. The model sees only the new object’s images at inference. It estimates direction for each view and combines the four scores using their known relative rotations to choose a front. We evaluate against the curated OA heading. This is an orientation predictor. Its performance concerns a component used for preparing data for a generative model.

| Source of 64 training labels | Familiar set, held-out objects | Difficult set, held-out objects |
| --- | ---: | ---: |
| Curated OA pose | 95.39% | 85.64% |
| Orient Anything V2 | 94.21% | 75.13% |
| Codex picking the front | 95.26% | 70.97% |
| Codex matching a curated template | — | 85.41% |
| Counterbalanced reader, curated template | — | 85.10% |
| Counterbalanced reader, specialist-selected template | — | 64.28% |

On the difficult set the curated pose labels beat labels from the unprompted Codex reader by **14.67 points [0.82, 32.55]**. Providing the template to the automated reader, as the lab did for its annotators, reduces that difference to **0.23 points [−2.35, 4.53]** in the first run and **0.54 points [−2.91, 4.76]** in the counterbalanced run. In a separate split holding out entire categories from training, the curated labels gave 79.96% vs 81.74% using the first template-aware reader, and 73.14% using the second. The release covers small, uneven category counts and the variation between model readers matters. A human choosing the desired orientation of one category example can supply important information. The measurements do not establish a steady need for per-object visitor labels once the model has that reference.

## Reproduction

Run with NumPy and SciPy. The arrays contain embeddings, anonymous source groups, relative view angles, curated labels and model predictions. Individual human ballots are absent. The reference templates are additional assets beyond the 64 used to train the classifier. The template-aware teachers can see the lab’s chosen category reference. For 11 categories the specialist selects the same template orientation as the lab.

```sh
python3 -B transfer.py current.npz
python3 -B transfer.py balanced.npz
python3 -B compare_templates.py balanced.npz
```

The encodings come from a frozen timm DINOv3 ViT-S/16, resizing each view to 224×224 via bicubic interpolation and using the checkpoint's specified normalization. We normalized the embeddings to unit norm and fitted a kernel ridge head using the kernel exp(−squared distance) and penalty 0.05. We held out groups of assets connected by a shared creator or a mean nearest-view cosine similarity >0.95. The first and second sets have 103 and 77 groups. The five folds share zero groups between training and test. The category-held-out split additionally excludes train assets sharing a creator or near-identical appearance with test assets. We average over 32 draws and resample categories 5,000 times for conditional intervals. No candidate position is a feature. Each view’s stored angle is relative to the first randomly shuffled image. Reordering every object's four inputs independently preserved all reported metrics in a one-draw verification run. The specialist inputs and renderings were joined by verifying all four source hashes per object. Images come from the distinct [3D data packets](../data/) and the [specialist](../specialist/). [Feature model](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)

The view readers are separate Codex sessions with the task and image sheets only. Exact model snapshots are unavailable. The first use of templates and the direct-front result come from separate readers. For the counterbalanced test, we fixed the selected category references, balanced the four categories with differing labels across the two readers, shuffled test rows in identical order, and presented each reference next to the four numbered choices. Each reader returned one option even when unsure. Both answer files contained exactly the expected IDs in the expected order. The comparison is exploratory following the initial results on the same assets. [Counterbalancing](balanced.py) · [Input assembly](assemble.py) · [Training](transfer.py)
