# Does a “same item” tap improve synthetic training pairs?

Adobe Research and MIT CSAIL hired Prolific participants to answer a question about two generated pictures. Do they depict the same specific object? People could discount changes in viewpoint, lighting and background, and inspect whether the shape, material and details matched. The team used the votes to evaluate ID-Sim, its image similarity model. The original OminiControl researchers had used GPT-4o to filter this same pool of synthetic pairs for training a subject-conditioned image generator. This gives the tap a specific purpose, assessing whether a training example depicts the same product in different settings. [ID-Sim paper, Appendix D.2](https://arxiv.org/html/2604.05039v1), [participant screen](https://arxiv.org/html/2604.05039v1/figures/supp/task_page.png), [OminiControl paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Tan_OminiControl_Minimal_and_Universal_Control_for_Diffusion_Transformer_ICCV_2025_paper.pdf)

**The automatic filter admitted pairs that people frequently judged different.** I recovered the source descriptions and three original quality scores for all 1,998 distinct pairs. All original consistency ratings matched. Of the 926 benchmark pairs that passed the published collection_2 filter, the average fraction voting “same” was 50.9%. Only 34.1% reached Adobe’s 80% agreement threshold for a positive. This describes the benchmark sample, which oversamples high GPT consistency scores. It measures agreement with the instructed human criterion. [Original filter](https://huggingface.co/datasets/Yuanshi/Subjects200K#quick-start), [Subjects2k construction and labels](https://huggingface.co/datasets/chaenayo/Subjects2k)

## Does a trained filter improve on new products?

I reserved 256 image pairs by a hash of their source row before scoring any models. They cover 251 requested item names. Excluding every instance of those names from training left 1,662 other pairs. All 3,996 source image files had distinct hashes. The decision was to retain the best 64 of the 256 pairs. The primary outcome averages the share of people saying “same” for those 64 pairs. Average precision (AP) uses the authors’ binary 80% threshold across the whole ranking.

| Selector | Human “same” among retained pairs | AP |
| --- | ---: | ---: |
| Published ID-Sim V3-L | 60.6% | 0.402 |
| Qwen3.5-9B with ID-Sim | 62.0% | 0.429 |
| Blinded Codex vision judgments | 66.2% | 0.477 |
| Codex with Qwen and ID-Sim | **68.5%** | **0.483** |
| Codex with a readout fitted on 64 human taps from other products | 66.5% | 0.467 |
| Codex with a readout fitted on 256 human taps | 67.6% | 0.480 |
| Codex with a readout fitted on 1,024 human taps | 68.2% | 0.483 |
| Codex with a readout fitted on 1,024 automatic targets | 66.9% | 0.479 |

The gain from 1,024 human labels over the strongest fixed automatic combination was −0.3 percentage points, with a 95% bootstrap interval of −3.7 to +4.3. The target learned was a filter score. A generator fine-tune and downstream benefits remain untested.

The automatic combination averages the ranks of Qwen and ID-Sim and blends their joint ranking equally with Codex. The fitted ridge readout uses six model scores, differences between the two ID-Sim embeddings, and Qwen’s last hidden state. Each training example contributes one vote sampled from its first three recorded answers. The matched control uses the same items with an automatic consistency score. I repeated sampling 64 times. Label-free ranks use the available image pool. The test bootstrap groups by requested item name and recomputes the retention threshold. The intervals are conditional on the archived data and fitted models. Several alternative readouts were explored on the same packet, so the comparison is exploratory.

## Does a human help with the specific pair they see?

I kept the first 32 automatically ranked pairs, requested one archived answer on each of ranks 33–96, and kept another 32 from those 64. “Same” answers came first and the automatic ranking broke ties. I scored the retained pairs against separate archived votes. This uses 64 taps for a batch of 256 new candidates.

| Ballot sampling assumption | Automatic ranking | With 64 taps | Change, 95% interval |
| --- | ---: | ---: | --- |
| First three stored votes per pair | 68.5% | 73.2% | +4.8 points [−1.1, +11.3] |
| All stored votes per pair | 68.5% | 74.2% | +5.7 points [+0.3, +11.5] |
| Mixed initial panel whenever any disagreement was recorded | 65.8% | 68.6% | +2.8 points [−2.6, +8.5] |

The authors report collecting extra ballots after initial disagreement. The public lists have no timestamps and include 637 unanimously rated items with more than three ballots. Randomly splitting the complete lists can overstate reliability when collection depends on agreement. The last row conditions the initial three on containing both answers for every mixed item. These are sensitivity analyses. The intervals resample requested item names conditional on the automatic shortlist, averaging over 1,000 ballot draws.

## Could the same answer verify a visitor?

I formed a reference decision from two agreeing ballots. Among the first three stored ballots, this covered 74.2% of image pairs. The withheld human vote matched that reference 82.7% of the time and the blind Codex answer matched it 77.4% of the time. Their difference was +5.3 points [−0.5, +11.2]. Under the mixed-panel assumption the human and model figures were 79.4% and 79.6%. A binary response also permits 50% success by random guessing on a single challenge.

Participants saw instructions, answered on a desktop, and passed attention checks. The published screen shows 18 comparisons and the study estimated 10–20 minutes overall. The release lacks individual response times, skips, retries, and participant identifiers. Its votes establish an evaluation use for the question. The measured agreement gives little basis for a standalone gate. A fresh pilot would need a fixed count of independent raters per pair, mobile first-attempt accuracy and elapsed time, and a separate panel for scoring the retained outputs. [Participant instructions](https://arxiv.org/html/2604.05039v1/prolific_landing.png), [annotation method](https://arxiv.org/html/2604.05039v1)

## Reproduction

Run `python replay.py` with NumPy, SciPy and scikit-learn. The script downloads the pinned 608 KB public vote file and checks its SHA-256. `python replay.py --votes /path/to/info.json` works offline. The supplied `signals.npz` contains frozen model features, anonymous group indices for the requested products and a flag for the original automatic filter. The row order is the lexicographic order of unique source pair IDs. `results.json` is the replay output.

The 2,000 published records contain two repeated pair IDs. For one the two vote lists differ after the first three entries. I used the last record per ID, yielding 1,998 unique pairs and 10,019 votes. Both lists for the duplicate present in the blind test agree. The underlying Flux-generated pairs come from Subjects200K (Apache 2.0). The derived Subjects2k benchmark and ID-Sim implementation use MIT licenses. [Pinned benchmark](https://huggingface.co/datasets/chaenayo/Subjects2k/tree/22d6445550c1b4418110f1bd0f277d75ac1b4bd6), [source](https://huggingface.co/datasets/Yuanshi/Subjects200K), [pinned specialist](https://github.com/JuliaChae/id_sim/tree/1985c3ed1baeba92aad979b6bb7da2c8105ea68b)

I ran the public ID-Sim V2-B and V3-L adapters at 448 pixels on the local Apple GPU, extracting class and patch scores. V3-L used timm’s public DINOv3 weights with query and value biases preserved, remapped to Meta’s native backbone. The class score reproduced AP 0.399 over the original 2,000 rows, compared with the paper’s 0.406. Qwen saw the two images side by side at 256 pixels each and supplied a Yes–No logit margin. Two Codex readers each scored 128 opaque cases based on the original instructions, estimating the probability of “same” from sheets with four pairs, 300 pixels per image. One reader conducted the analysis and was blind to the item mapping and individual outcomes while scoring. Each item had one model pass. The exact GPT-6 family snapshots are unavailable. The model resolutions and study presentations differ. [V3-L adapter](https://huggingface.co/chaenayo/id-sim_dinov3_vitl16_cls_patch), [V3-L backbone](https://huggingface.co/timm/vit_large_patch16_dinov3_qkvb.lvd1689m), [local Qwen checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit)

## Earlier search for the Krea portrait use case

Krea reports training with human comparisons to preserve identity across changes in expression, pose, lighting and occlusion. Its report gives no isolated effect size for these labels. Two public studies allowed narrower tests. [Krea technical report](https://www.krea.ai/blog/krea-3-technical-report)

- CC-AlignBench has two fictional people, 40 single-person prompts, six different personalization methods and 12 human judges. The criterion combines appearance, clothing and instruction following. On pair preferences inferred from 1–10 scores, the authors’ 18-aspect GPT judge agreed with independent raters 68.9%, one human 67.0% and three humans 70.5%. A cross-person readout trained on 64 inferred preferences reached 65.3%. [Data and paper](https://github.com/ReinaIshikawa/D-GPTScore)
- Guo and colleagues rendered synthetic faces frontally or with a 45° yaw difference. People ranked six independently generated face pairs by within-pair similarity. After training on frontal examples only, adding 64 pose-specific comparisons improved agreement on new poses. With pose-matched history, ArcFace, SFace, DINOv3, simple image features, the authors’ six networks and a blind Codex reader, adding 48 human-derived training comparisons changed agreement from 65.3% to 65.0% on random pairs and 68.6% to 68.5% on model-disagreement pairs. The task uses four different faces per inferred choice, making transfer to a shared-reference portrait edit uncertain. [Paper](https://arxiv.org/html/2605.12619v1), [data](https://osf.io/bzx4e/)
- CausalFace has direct synthetic pose, lighting and expression annotations. Its sole official download is hosted on a domain blocked by this runtime. IDFACEIQA mixes fictional and real references and supplies aggregated scores with ambiguous source membership. A verified public sample of raw Krea-style taps comparing two edits from the same model and fictional reference under a matched instruction remains an open gap. [CausalFace](https://hliang2.github.io/BenchmarkingReco/), [IDFACEIQA](https://huggingface.co/datasets/aleizb/IDFACEIQA)
