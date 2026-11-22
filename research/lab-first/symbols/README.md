# Can one recognition tap select a clearer symbol?

**Retire this direction for a task that needs a reliable known answer, an advantage for first-time humans, and useful incremental data.** On 520 pairs of drawings, a calibrated automatic selector chose versions that independent readers recognized 74.99% of the time. Giving it one real tap per candidate changed this to 75.19% (+0.20 percentage points, paired 95% interval −2.28 to +2.49). On readers' first trials, 80/125 people chose correctly and a specialist got 110/125 on the same questions. A narrower use remains plausible for evaluating unfamiliar GUI icons, where the evidence below is limited to five sets.

## Where a lab used the signal

University of Tokyo researchers and collaborators commissioned five icons for each of nine image filters. Crowd workers saw the filter and compared candidate icons for comprehensibility. An optimizer assembled complete grids. A second study asked people to pick the intended icon from nine, with at least 50 valid assessments per grid. The best grid by the optimization criterion scored **38.99%** correct, versus **36.90%** for the designer's grid. The paper reports a correlation across five grids (R²≈0.923), with uncertainty for the 2.09-point difference unresolved. The reported ≈1.67 seconds is for visually finding an icon just shown in a separate memory task. The original collection used at least seven judgments per comparison, tutorials and repeated quality checks. This documents a research selection decision with human-designed assets. [Laursen et al., §§4–5 and Fig. 4](https://elenagarces.es/pdf_papers/laursen_PG2016_icon.pdf) · [Stimuli and tutorials](https://www.lasselaursen.com/wp-content/uploads/2023/05/pg2016-supplemental.pdf)

Fan, Hawkins, Wu and Goodman trained a sketch–object correspondence model on a distribution of actual guesses. An independent group of 112 viewers matched drawings to objects. The 32 response frequencies, including errors, served as the targets for a neural adapter on VGG features. A pragmatic sketcher used those scores to predict drawing choices in held-out contexts. The sketcher with direct access to measured human correspondences fit behavior better than the version using the trained adapter (reported Bayes factor 105.71). The evidence concerns a cognitive model's fit to behavior. Downstream gains for a current generator and intent to acquire fresh labels remain open. The 2026 Iconix system generates grids and evaluates designer usability and workload, which leaves the recognition-training question open. [Fan et al., Fig. 4 and Visual Encoder Training](https://cogtoolslab.github.io/pdf/fan_cbb_2019.pdf) · [Iconix, CHI 2026](https://doi.org/10.1145/3772318.3790694)

## Direct GUI check

We reconstructed the original and filtered pictures and the five tested grids from the paper PDFs. For each named filter, Qwen3.5-9B selected one of nine icons. We rotated one shuffled order through all nine positions, holding the order fixed within a grid for each rotation. The 405 predictions cover 45 unique grid–filter combinations. The selector maximized mean probability of the intended letter across filters and rotations. It chose the **designer's grid**, giving a published human outcome of 36.90%. It also chose that grid by its own hit rate. The crowd-chosen grid scored 38.99%. Qwen's own top-choice accuracy was 28.40% on the designer grid and 14.81% on the crowd grid.

This comparison uses published human means. The four optimized grids already depend on crowd input. Our reconstruction adds letter labels and uses the long filter names from the supplement. Individual GUI reader responses, per-item timing and uncertainty about the ranking are unavailable in these materials. The absolute human success rate is a poor basis for a known answer.

## Selecting drawings for new adult readers

Hawkins et al. asked readers to match one sketch to one of four similar rendered chairs. The drawing was made for a specified chair, providing the answer key. We paired the first and last drawings by the same artist of the same chair with the same three distractors. The released recognition table includes correctness and milliseconds. The 'yoked' readers saw an artist's sequence. The 'scrambled40' readers saw sequences spliced across artists. They are separate session pools. Completion, instructions, bonuses, feedback and catch trials affect these measurements. [Hawkins et al., Nature Communications 2023](https://www.nature.com/articles/s41467-023-37737-w) · [Data and task code](https://github.com/hawkrobe/graphical_conventions/tree/64b2f7ea4c5c3c0b60ee2a67cd65dfc7c6a5197d)

We fit selectors on the first study (519 complete pairs, 65 artists, 1,812 evaluation-style clicks and 1,646 donor clicks). We tested on the separate replication (520 pairs, 65 new artists, 100 donor sessions with 1,600 taps and 125 evaluation sessions with 2,000 taps). Both studies use the same 16 chairs. No calibration drawing has identical pixels to a test drawing. Reader IDs identify sessions. We verified disjoint IDs across arms and studies, disjoint artist IDs across studies and identical choice sets within pairs. The calibration experiment has 17 pairs with missing endpoint images, excluded before scoring. All 520 replication pairs have both images.

The specialist learns the **intended chair IDs** from calibration drawings with kernel ridge regression on frozen DINOv3-S and SigLIP2-B features. Scores used for calibration are out of fold by artist. Qwen sees the sketch and the four rendered chairs together at reduced resolution, with a shuffled order shared by the paired variants. Its input excludes the key and reader histories. A logistic model uses the target's score margins from Qwen, both specialist encoders, direct sketch-to-rendering similarities, and early/late and repetition indicators to predict reader success. The automatic selector uses historical human calibration. Its new-label cost per pair is zero. The added signal is the correctness of a new reader's choice, learned on the calibration cohort. We average exactly over possible single-tap outcomes from the donor pool for each drawing and break ties evenly.

| Selection rule | Recognition of selected drawing | Change vs calibrated automatic, pp (95% interval) |
|---|---:|---:|
| Random variant | 69.75% | −5.24 [−9.10, −1.48] |
| Qwen target margin | 70.42% | −4.57 [−9.88, +0.38] |
| One tap per drawing, human only | 71.35% | −3.64 [−7.78, +0.36] |
| Specialist target margin | 74.12% | −0.88 [−4.05, +2.35] |
| Calibrated automatic | 74.99% | reference |
| Automatic + one tap on one randomly chosen candidate | 74.73% | −0.26 [−2.62, +2.08] |
| Automatic + one tap per candidate | 75.19% | +0.20 [−2.28, +2.49] |
| Automatic + all available donor taps | 75.44% | +0.45 [−2.48, +3.31] |
| Automatic + two shuffled taps | 74.45% | −0.54 [−2.39, +1.22] |

Each pair receives equal weight. For each selected drawing we use the mean correctness of its independent evaluation clicks. Paired 95% intervals use 4,000 crossed exponential bootstrap weights on artist and evaluation session, conditional on fitted models and these 16 chairs. Donor sessions are nested in artist. The shuffled control preserves target, early/late and repetition condition. The binary Brier score for predicting individual clicks moves from 0.19570 to 0.19206 with one tap (change −0.00365, interval −0.00845 to +0.00075, lower is better). The estimates allow modest benefit or harm. This is a retrospective decision replay, with repeated exposures and feedback in both groups.

### Known answer on the same questions

| Subset | Independent human clicks correct | Median recorded time | Qwen | Specialist |
|---|---:|---:|---:|---:|
| All 1,040 drawings | 1,399/2,000 (69.95%) | 4.32 s | 37.85% | 84.45% |
| First experimental trial for each reader | 80/125 (64.00%) | 6.93 s | 32.00% | 88.00% |
| All donors correct | 994/1,277 (77.84%) | 4.09 s | 39.70% | 90.13% |
| Forecast human success ≥90% | 86/92 (93.48%) | 3.42 s | 52.17% | 100% |
| All donors correct and both models miss | 55/85 (64.71%) | 4.62 s | selected for error | selected for error |

Model accuracy here weights each drawing by its number of test clicks. The last row deliberately selects model failures, so only the fresh human rate is informative. The easier subset covers 53 drawings, and the specialist recognizes all 53. The specialist has prior experience of the 16 target identities, a realistic advantage in a fixed symbol inventory. Qwen has a strong position bias and sees each chair question in one ordering. The source timer starts while the screen is hidden for one second. Approximate first-trial visible time is therefore 5.93 s, and only 5/125 are correct within three visible seconds. Initial instructions and quiz take additional time. First-time phone performance remains unmeasured. [Timing and response code](https://github.com/hawkrobe/graphical_conventions/blob/64b2f7ea4c5c3c0b60ee2a67cd65dfc7c6a5197d/experiments/recognition/js/jspsych-image-button-response.js#L168)

## Does the particular wrong answer add information?

Long et al. released museum visitors' actual taps on bird, dog, fish, rabbit or “don't know,” with age group, session, drawing and latency. Children saw labeled photos on buttons after photo practice. We used the animal subset with matching PNGs and the authors' leave-one-drawing-out VGG predictions. Qwen saw the same drawings with text choices in fixed order. We included reported ages 3 through 10+, at least four photo checks and ≥75% photo accuracy. We retained all sketch latencies. A hash split reader sessions into donor and evaluation groups, keeping drawings with at least two donor and one evaluation responses. That leaves 483 drawings by 387 artists, 1,943 taps from 120 donor sessions and 1,766 taps from 136 held-out sessions. For example, among 437 dog trials, readers picked dog 196 times, rabbit 92 times and “don't know” 55 times. [Long et al., Nature Communications 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10853520/) · [Released answers and drawings, CC BY-NC-SA 4.0](https://github.com/brialorelle/drawing_production_and_recognition/tree/36fde040913d7c9615c5fe851fa22b4c04e78236)

We predict the whole five-choice distribution with multinomial regression on Qwen scores, VGG probabilities and the intended animal, using five folds by artist. Training uses other artists' donor clicks, predicting one donor's choice from a different donor's tap. Evaluation averages over the possible single donor taps for the held-out drawing. The multiclass Brier score is **0.60208** with automatic inputs, **0.60053** with the added correct/incorrect bit, and **0.60185** with the full answer. The full answer changes loss by −0.00023 [−0.00256, +0.00219] versus automatic and +0.00132 [−0.00011, +0.00281] versus the bit. Intervals use the same crossed bootstrap, conditional on the donor pool and fitted models. This measures forecasting. Children choose correctly on 955/1,766 trials (54.08%, median 3.57 s), Qwen gets 66.93%, and VGG gets 59.51% on the same trials. Generalization to adult GUI readers and the value of larger panels remain open.

## Reproduction

Copy this folder to a scratch directory. Run there with Python 3.12, NumPy 2.3.5, SciPy 1.18.1 and Pillow 12.3.0. The CPU replay fetches the pinned public chair archive (about 208 MiB) and two small museum CSVs into `.work/`. The archive here contains scripts, our model scores and aggregate results. The last two commands print the contents of `results.json` and `animal_results.json`.

```sh
export PYTHONPATH=.
python3 prepare.py
python3 gui.py
python3 analyze.py
python3 animals.py
```

We replayed both result files byte for byte from freshly retrieved, pinned human data and the saved model scores. We checked all 405 rerendered icon panels for byte identity, verified the model weight hashes, and exactly reproduced two fresh Qwen predictions per task after the final script cleanup.

For fresh inference, use a scratch copy with only the six Python scripts. Rendering additionally uses PyMuPDF 2.1. Place the pinned Qwen snapshot at `weights/qwen/` and the two timm `model.safetensors` files at the paths below. The Qwen runner uses MLX-VLM 0.7.12 and MLX 0.32.4 on Apple Silicon. It resumes saved responses. The specialist uses PyTorch 2.15.0, timm 1.0.31 and safetensors on CPU. [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [4-bit snapshot](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631) · [DINOv3 weights](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/3bf4720a82ec2066db88137180ff1f83a675cef0) · [SigLIP2 weights](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli/tree/4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82)

```sh
export PYTHONPATH=.
python3 prepare.py --render
python3 gui.py --render
python3 animals.py --render
python3 specialist.py weights/dino3.safetensors weights/siglip2.safetensors
python3 qwen.py weights/qwen panels
python3 qwen.py weights/qwen gui
python3 qwen.py weights/qwen animals
python3 analyze.py
python3 animals.py
```

A decisive change in evidence would require reader-level outcomes on **newly generated GUI symbols**, fixed distractors and held-out first-time readers. The critical endpoint is the improvement in their correct first selections after one donor tap per candidate, measured against a specialist with the same historical labels. The public GUI study supplies grid averages, and the sketch releases supply enough reader-level data to measure this endpoint in adjacent domains.
