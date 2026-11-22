# Can a brief recognition test improve a lab’s image selection?

**The first repeat is generally too easy.** In two independent releases, people recognized over 96% of immediately repeated images. A single response at that delay gave little help in selecting a picture that other people would remember. The clearest use for fresh human measurements was resolving close model rankings with a panel tested after a longer delay. Exact matching of displayed images is straightforward for software. The signal of interest to a lab is *which images people forget under interference*.

## What labs have demonstrated

MIT and KU Leuven’s **GANalyze** used a predictor trained on human repeat detection to learn an editing direction for BigGAN. In an independent Mechanical Turk experiment, a viewer saw one variant per latent seed and pressed a key on recognizing a repeat after 34–139 intervening pictures. Figure 7A shows roughly **51% recognition for the original and 58% for the most enhanced version**, with 40% for the least memorable version. The reported mixed-effects slope was 1.92 [1.71, 2.12]. Each image averaged 3.16 viewers across thousands of generated images. The experiment validated a direction averaged over many edits. Its per-image sample size has a different interpretation from reliably picking a winner for an individual seed. [GANalyze §3.4, Fig. 7](https://arxiv.org/pdf/1906.10112#page=7)

Adobe Research’s **Henry** trained on delayed human brand memory, and its SEED method produced ad stories. The reported 44% gain uses a learned evaluator. Human reviewers compared story preferences. **MemCoach** (2026) uses learned memorability to score edits and people to evaluate feedback. These document a lab use for a learned signal. The incremental value of buying immediate repeat labels is an open question. [Adobe WACV paper §5](https://openaccess.thecvf.com/content/WACV2025/papers/Si_Long-Term_Ad_Memorability_Understanding__Generating_Memorable_Ads_WACV_2025_paper.pdf), [MemCoach](https://arxiv.org/abs/2602.21877)

## Which photo would a different audience remember?

I reconstructed individual recorded hits, misses and first-presentation false alarms in **MemCat**. The participant watches a stream and presses a key whenever an image repeats. A miss is an expired response window. The session requires an initial exposure, the intervening stream and an opportunity to respond. The lag below is onset to onset. All images had 600 ms exposure and 800 ms blank. At the shortest lag, 24,723 of 25,575 eligible trials were hits. The short vigilance and longer target pools have distinct photos. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6911686/), [raw trials and photos](https://osf.io/kvghu/)

I scored 8,000 target photos from animal, vehicle, food and landscape categories and 9,991 decodable general vigilance photos with the published LaMem-trained PerceptCLIP ViT-L/14. Nine source filler files failed decoding. Five folds kept entire target subcategories or filler visual clusters together. Three folds fit a lag-specific readout of the scalar score and 768 features, one chose regularization and the contribution of a human observation, one tested. Only online workers supplied fitting labels or probes. The 249 Leuven students supplied the independent outcomes. On target photos, Spearman correlation with pooled late rates rose from 0.727 frozen to 0.767 calibrated. Pretraining overlap with source photos is unaudited. [PerceptCLIP paper](https://arxiv.org/abs/2503.13260), [pinned checkpoint](https://huggingface.co/PerceptCLIP/PerceptCLIP_Memorability/tree/3cbd14123ef9af65d879cb67a3453b9da85688d9)

For each disjoint pair of visually similar photos in a group, choose the one with the higher predicted later hit rate. Compare the model’s choice with its choice after k fresh outcomes **per candidate** (2k per decision). The update shrinks the observed hit fraction toward its lag-specific prediction. I integrated over every possible hit count when drawing k observations without replacement from the actual recorded outcomes. The ranking decision is retrospective. Images are matched alternatives, with distinct content. The intervals are 95% cluster bootstraps of the paired difference, conditional on the fitted models and participant pools. Times are rounded.

| Probe lag → test lag | Pairs | k | Student hit rate for model choice | Change in percentage points [95% interval] |
|---|---:|---:|---:|---:|
| 1.4 s → 7–9.8 s | 2,566 | 1 | 85.29% | +0.06 [−0.01, +0.16] |
| 4.2–5.6 s → 7–9.8 s | 2,411 | 1 | 85.02% | +0.08 [−0.09, +0.25] |
| Same pairs | 2,411 | 3 | 85.02% | +0.45 [+0.06, +0.85] |
| 28–47.6 s → 112–210 s | 3,943 | 1 | 69.22% | −0.04 [−0.17, +0.09] |
| Same pairs | 3,943 | 3 | 69.22% | −0.04 [−0.27, +0.19] |
| 49–110.6 s → 112–210 s | 3,933 | 1 | 69.21% | −0.03 [−0.16, +0.09] |
| Same pairs | 3,933 | 3 | 69.21% | +0.06 [−0.14, +0.26] |
| Same pairs | 3,933 | 10 | 69.21% | +0.35 [+0.05, +0.67] |
| Same pairs | 3,933 | 20 | 69.21% | +0.56 [+0.18, +0.95] |

The 4.2–5.6 s three-response gain shrank to **+0.02 pp [−0.19, +0.20]** for later online viewers. The 20-response longer-delay gain was **+0.57 pp** online, **+0.66 pp** for students with first-presentation false alarms subtracted, and **+1.17 pp [0.18, 2.13]** for the closest third of model rankings among students. One 28–47.6 s outcome helped probability estimation slightly (student Brier 0.202208 → 0.202126). Changing a ranking requires crossing the other candidate’s score. Probes and test responses come from different people for each image. The online secondary analysis shares an overall worker pool. The raw release includes attention-screened blocks. Intervals are exploratory and unadjusted across comparisons.

**The earliest tested lag bin with a single-response forecasting gain in both audiences was 4.2–5.6 s.** The student Brier score for the 7–9.8 s outcome improved from 0.128065 to 0.127969, a change of −0.000096 [−0.000160, −0.000033]. The online change was −0.000064. At 2.8 s the student interval included zero. This places the shortest detectable signal in this experiment on the scale of a few seconds, with a small effect on the probability forecast.

## Same artwork after seconds and in a gallery

The University of Chicago Brain Bridge Lab released trial sequences for 86 contest artworks. Different people saw the same artwork as a short catch or a long target. The authors selected high- and low-scoring works for exhibition, and 62 Chicago gallery visitors later rated recognition of the 39 exhibited works. Online memory and gallery recognition correlated at r = 0.63. Across all 86, subjective expectations of memorability correlated only r = 0.10 with measured memory. This is a concrete reason to ask people to recognize a repeat. [2026 study](https://journals.sagepub.com/doi/10.1177/09567976261483544), [original task, data and notebooks](https://osf.io/y3mdr/)

The task source shows 1.2 s per artwork and 0.8 s fixation. I followed the authors’ reconstruction of 119 analyzed participants (127 engaged in sensitivity analysis). I excluded 121 catch records whose designated repeat preceded the designated first appearance, before restricting to the 86 contest works. Each person contributed at most one outcome per work. **At 2 s, 263/273 were hits**, and the item-level Spearman correlation with 26–38 s recognition was 0.003 (83 works). At 4–6 s it was 0.53 (86 works, 1,051 trials). Different numbers of observations and floor/ceiling effects affect this comparison.

I held both candidates out of a ridge fit for every pair entered under the same artist brief, using the PerceptCLIP score and embedding, plus the published ResMem score for the gallery endpoint. Both models learn from all other eligible works. The augmented model also learns a coefficient for k actual outcomes by minimizing expected squared error over possible k-person samples. Intervals resample works, accounting for works shared across pairs, conditional on fitted rankings. The gallery endpoint is the authors’ released IP_HR recognition score on the 0–1 scale. The selected exhibition covers extremes of online memory, limiting generalization.

| Probe | k per work | Change in later online hit rate, pp | Change in gallery score, points out of 100 |
|---|---:|---:|---:|
| 2 s | 1 | −0.04 [−0.33, +0.36] | −0.23 [−0.70, +0.01] |
| 4–6 s | 1 | +0.14 [−0.27, +0.89] | +0.07 [−0.40, +0.59] |
| 4–6 s | 3 | +0.60 [−0.55, +2.61] | +0.15 [−0.48, +0.81] |

For 4–6 s probes the automatic selector scored 89.78% online and 85.34/100 in the gallery. The 2,167 and 451 possible pairs reuse just 86 and 39 works respectively. The authors’ two aggregate files linked uniquely on online corrected recognition and gallery score. This join recovers identities for scoring only. The task used a stream and an R key. A standalone forced choice between an old image and a foil would require fresh validation.

## Exposure and the shortest useful test

Within each online study, scheduled exposure duration is constant. Its between-image variation therefore contributes zero by design. Inserting intervening pictures changes both delay and interference. These records cannot isolate the effect of screen time or establish a universal minimum lag. In a separate rapid-stream manipulation Potter and Levy measured about 62% recognition at 500 ms per picture and over 90% at 2 s per picture. Isola et al. found stable image rankings across delays of tens of seconds to about 40 minutes with about 30 observations per image and delay. Holding exposure fixed is essential when evaluating a specific edit. [Potter and Levy](https://pubmed.ncbi.nlm.nih.gov/5812164/), [Potter’s follow-up](https://pubmed.ncbi.nlm.nih.gov/1003124/), [Isola et al. §2.4](https://people.csail.mit.edu/torralba/publications/Isola_memorabilityPhotos_PAMI2014.pdf)

A decisive follow-up would hold out whole edit families and randomly assign one variant per consenting viewer. Fix exposure, compare 2 s and 4–6 s probes at equal budgets, and let a separate cohort recognize each variant after several minutes. Score the chosen variant by hit rate minus false alarms, including a prespecified stratum of near-tied model scores. This directly tests how well the observed effects transfer to edits of the same image.

## Reproduction

The two JSON reports include all lag and budget conditions, uncertainty intervals and controls. `artwork.npz` contains per-work aggregate statistics and the feature similarity matrix. Run `python artwork.py` in a scratch copy containing that file for the short-to-long and gallery analyses. NumPy and SciPy suffice. Full local inputs and cached model scores are in `/private/tmp/lab-first/memory`. From there, run `python analyze.py` and `python artwork.py` to regenerate both reports.

For a fresh run, copy the Python files and `sources.json` into an empty scratch directory. Use Python 3.11+ with NumPy, SciPy, pandas, openpyxl, scikit-learn, Pillow, torch, torchvision and transformers 4.45.2, and curl. Downloads total about 3.2 GB. Inference used Apple MPS with a half-precision encoder and float32 head. Library and device changes can slightly affect neighbor matching. The manifest pins source hashes. The archive contains aggregate outcomes without participant identifiers or images. Observe the original OSF terms and image rights.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=2
python download.py
python infer.py cat
python infer.py art
python parse.py
python fit.py
python analyze.py
python artprep.py
python artwork.py
```
