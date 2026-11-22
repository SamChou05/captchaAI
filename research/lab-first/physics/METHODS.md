# Reproducing the physics selection experiment

## Saved results

Use Python 3.12 with NumPy and SciPy. The numeric analysis used NumPy 2.5.4 and SciPy 1.18.1. From this folder run

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python3 verify.py --rerun
```

This verifies the full count graph, seeded selection, both Codex readers, model-score coverage, unique vote totals and separation of probe and evaluation opponents. It reconstructs the primary and allocation reports and compares their values to the archived JSON. To write the reports, use `python3 evaluate.py` and `python3 allocation.py`. The supplementary student and calibration analyses run with `python3 adapt.py` and `python3 calibration.py`. Intervals have the form [estimate, lower, upper] in percentage points except the explicitly labeled margin mean squared error.

## Data and identification

Rapidata's revision `d2be9313e672b83e37bcf73c76f23510cce0b879` contains 272 Parquet files. We downloaded and checked their hashes against the Hugging Face manifest. The card describes an earlier count of 22,625 rows and 298,700 votes. The actual records at this revision contain 135,765 unordered URL pairs and 798,810 votes. We retain the association of votes with exact clip URLs in the released table. Each original vote indicates side A or B. The metadata indexed here omit timestamps, demographics and worker quality scores. Public annotation license CC BY 4.0. Original Physics-IQ footage and model outputs have their own terms. [Pinned dataset](https://huggingface.co/datasets/Rapidata/image-to-video-physics-human-feedback-benchmark/tree/d2be9313e672b83e37bcf73c76f23510cce0b879) · [Dataset methodology](https://www.benchmark.ai/world-model-physics/methodology) · [Original Google DeepMind benchmark](https://arxiv.org/abs/2501.09038)

- `catalog.json.gz` is UTF-8 JSON compressed with gzip. `paths[i]` is the vendor URL. `meta[i]` contains indexes into `scenes` (prompt descriptions) and `models`. The 62 descriptions describe 65 distinct scenes. We identify each scene by connected component of the graph of compared clips. The graph contains 7,233 unique clip URLs, 29 generator names and real footage.
- `counts.json.gz` contains one row per exact comparison [clip1, clip2, blind wins1, blind wins2, reference-visible wins1, reference-visible wins2]. Counts are unweighted. A missing condition has zero counts. The blind question asks which clip looks more realistic. The records use `looks_like_reference` for the reference-visible question. The vendor describes this condition as both judging realism with a reference and judging resemblance to the recording. We treat it as a separate outcome. The source lacks stable rater identifiers. Separating matchups guarantees separate response records, while different responses could come from the same person.
- `records.json` contains the query, held-out rival counts and signed model differences for each decision. Source and evaluation share candidate videos A and B. Each has the same starting scene and model name. People compared A and B to other rivals from different generators. We select a common input rival C and reserve different shared rivals D for evaluation. The 118 decisions come from 1,043 eligible cases requiring five common blind rivals and two common reference-visible rivals, with at least five responses per matchup. Six scenarios were excluded by a prompt filter for potentially hazardous content. The panel has 1,285 available probe votes, 8,345 unique blind evaluation votes (8,375 appearances across cases), and 2,940 reference-visible evaluation votes. Sampling seed 67490. [Selection](panel.py) · [Cases](cases.py)
- `blind/codex.txt` and `blind/second.txt` contain independent Codex judgments. Each line holds three 0–9 ratings in the randomized order shown in `records.json`. Each of the 40 sheets displayed three alternatives per case as rows of nine evenly spaced 142×80 images, typically three cases per sheet. Both readers judged physical realism from the strips. They saw no model names, source video identities, outcome labels or reference footage. The original human judges saw two full videos side by side. Viewers could potentially use information between these nine sampled frames.

The original candidates are distinct MP4s, 5.0–5.33 seconds long. `hashes.json` records each of the 412 video SHA-256 hashes, including 59 filmed references. Generated clips only appear as candidates and common opponents. The actual recording is available to reference-based machine controls. The conditioned scene and generator are shared by A and B, removing a generator identity shortcut for the selection decision. The schedule of observed rivals is adaptive. Some underlying clip matchups recur in cases within a scene, all of which remain together in estimation and resampling.

## Computation

1. For an unseen rival D, compute the fraction of actual votes won by each seed against D. Average these fractions over shared rivals, giving both candidates the same rival weighting. A selector choosing A receives A's fraction, choosing B receives B's fraction, and a tie receives their average. The headline is the mean over decisions. The sample gives each scene two decisions. Direct A vs B preferences are unobserved.
2. To simulate one tap, choose the queried candidate uniformly. Draw a real vote from its historical matchup against C. Keep that candidate if the vote favored it. Otherwise switch. For larger budgets, draw one, three or five votes without replacement for each of A and B vs C. Compare fractions and break ties uniformly. Standalone results exactly integrate the hypergeometric draws. Fitted models average 200 matched draws. This is a simulation using observed individual vote counts. We lack first-use timings, uncertainty, familiarity, skips and model access to the exact historical player.
3. Fit ridge models without intercept on differences scaled by their training RMS, penalty 10, using five prompt-grouped splits (seed 67491). Train on observed held-out-rival margins in historical prompts. The augmented model receives the additional probe as another predictor on each training and test case. The strongest single control is picked on training prompts, using a nonnegative score for its signed judgment and the new probe. A supplementary exact integration encodes the absolute margin percentile in the training fold and can reverse close automated choices preferentially. Transfer-only analyses sample 32 distinct training descriptions and one decision per description in each fold, apply two ballots per decision as labels, and query zero people on test cases. [Models and exact expectation](evaluate.py) · [Calibration](calibration.py)
4. Paired percentile intervals use 5,000 bootstrap draws over prompt clusters (seed 67492), conditional on the selected items, learned models, archived votes and simulated allocations. They reflect variation across prompt groups. Scope excludes variation due to hiring new raters or redoing the original tournament. Several methods and subsets are exploratory. [Pre-analysis plan and amendments](PLAN.md)
5. In the exploratory allocation comparison, reserve three random input rivals for both candidates and target the remaining rivals. Compare three votes per candidate against one rival vs one per candidate against each of the three rivals. The budget is six actual votes in both arms. With 30 votes, use five per candidate against each of three rivals. Repeat the entire partition, fitting and evaluation 200 times. [Implementation](allocation.py)

## Rebuilding the media-derived features

Copy this folder to a scratch directory. Staging the original media and model checkpoints requires tens of GB of storage. The saved numeric results above are sufficient for vote allocation and selection analyses. Stage the original files and run the scripts from the scratch copy, with `PYTHONPATH=.` and the relevant dependencies available.

```sh
python3 source.py data
python3 indexing.py
python3 panel.py
python3 videos.py
python3 frames.py
python3 peak.py
python3 source.py wm
python3 latent.py
```

Data retrieval uses huggingface-hub and requests. Indexing uses PyArrow. Source URLs are in the pinned dataset. The study used PyAV 19.0.2, Pillow 13.0, OpenCV 5.0, PyTorch 2.15.0 and Transformers 4.57.6 for V-JEPA. The local Mac GPU was used for the large models. `frames.py` builds contact sheets and 49-frame sequences. `peak.py` samples at 8 fps across the first five seconds and uses the most active one-second interval of the real recording. It measures the weighted overlap of cumulative grayscale change above a threshold of three intensity levels. This is the strongest control from the earlier three-generator study.

The WMReward implementation uses the pretrained Meta ViT-H encoder and predictor in FP16 via Transformers. We apply ImageNet normalization, predict the second eight frames of each 16-frame window from its first eight frames, and measure the mean cosine similarity to the target after normalizing the embeddings. Five windows start at indices 0, 8, 16, 24 and 32 of 49 uniformly sampled source frames. Additional features use the lowest score among these windows or a single 16-frame window spanning the clip. The released method supports ViT-H and defaults to ViT-G. Our reimplementation uses PIL bilinear resize and an HF port, with possible differences from the official native implementation. `measure.py` includes the formulae for the reference-informed controls, including cosine similarity between embeddings pooled over four spatial tiles per timestep. [Original scoring implementation](https://github.com/facebookresearch/WMReward/blob/f2af53737f64f12915f249f3ad18012e6afea1ba/compute_wmreward.py) · [ViT-H weights](https://huggingface.co/facebook/vjepa2-vith-fpc64-256/tree/b5eac8703e3efdc1547fbb6ddfbeb133dc0bdee5)

Use Transformers 4.45.2 for Kling. Its forward class and prompt template are fetched at a pinned source revision. `kling.py` evaluates the released LoRA-merged network in FP16 on 10 frames at 336×196 and the generation prompt. It returns visual quality, motion quality and text alignment. Motion quality is the main comparison for our task. A source matchup receives the sign of the candidate score minus the same anchor's score. The second teacher comes from the mean of the two independent Codex reader ratings. The true recording participates in the reference-based motion teacher. [Released weights](https://huggingface.co/KlingTeam/VideoReward/tree/4f26600130683e6f1de9f5d463887f28e8ef995c) · [Upstream class](https://github.com/KlingAIResearch/VideoAlign/blob/219ab9db64c045e5181a2202d11f686439351292/trainer.py)

```sh
python3 source.py kling
python3 kling.py .
python3 measure.py
python3 evaluate.py
python3 allocation.py
python3 adapt.py --export latent
```

The Kling stage skips items in an existing `kling.jsonl`. To rebuild that file, use a scratch copy containing the scripts and the two numeric reader files, alongside the staged inputs. `measure.py` reads the original reader files. Repeating Codex judgments produces an additional reader, with potentially different scores. Published model scores can vary by device, precision and decoder. The download stages were originally run through a local HTTP range downloader with SHA-256 verification. `source.py` offers a compact alternative using Hugging Face's snapshot downloader at the same revisions. [Supplementary PhyProbe scorer](PROBE.md)
