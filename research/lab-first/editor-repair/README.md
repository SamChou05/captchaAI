# Does a defect click improve an image repair?

**The strongest measured benefit belongs to a learned mask trained on expert brushwork.** Adobe and Penn independently evaluated the repaired images. Our two smaller experiments found that a single location carries information about a flaw, with little evidence that it improves the final repair over the strongest tested automatic policy. [Adobe study](https://arxiv.org/pdf/2208.03357) · [Local results and intervals](results.json)

## What the labs demonstrated

- **Adobe Research and Penn, ECCV 2022.** Five photography or design experts brushed visible errors in 4,795 filled images. They saw a loose box around the edit, a duplicate view of the fill and no source photo. The authors intersected the brush with the original hole, cross-checked labels and corrected about 10%. They trained a segmenter on 3,836 images and selected the checkpoint on 480 validation images. At inference they repeatedly refilled the predicted defect inside the original hole. On 500 LaMa examples, with 20 crowd judges per example, the fifth refill beat the original on 150 images, tied on 341 and lost on 9. Against five rounds of geometrically shrinking the hole, learned targeting won 131, tied 354 and lost 15. This is the relevant ablation for where to repair. The release contains initial fills, hole masks and consolidated brush masks. I found aggregate repair preferences in the paper, with individual repair votes unavailable in the release. [Paper, §§3, 6 and Tables 3–4](https://arxiv.org/pdf/2208.03357) · [Release](https://github.com/owenzlz/PAL4Inpaint/tree/e8cadf0105e78ea74a154c91c9ed7d092d06c3f5)
- **ICCV 2023 follow-up.** Experts spent about a minute per image across ten synthesis tasks. A learned mask directed a cropped, enlarged inpainting pass. At least five workers compared initial and repaired images for roughly 30 examples per task. Figure 7 reports preferences and ties. The paper used DALL·E 2 for those repairs and the public implementation offers SDXL. [Paper, §§3–4](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhang_Perceptual_Artifacts_Localization_for_Image_Synthesis_Tasks_ICCV_2023_paper.pdf) · [Author implementation](https://github.com/owenzlz/PAL4VST/tree/5c26feab93fa439a07c68efa0b20297ac3dd1b79)
- **Central South University and Dundee, CO-AID 2026.** Participants could choose no defect, give a global judgment, or click multiple locations and assign reasons. Following training and quality screening, 23 of 29 participants contributed annotations for 600 images. The authors used click density to train TranSalNet, passed its maps to GPT-Image-1 and illustrated four repairs. The evidence for these repairs is qualitative. The released coordinates permit a genuine singleton analysis. Each singleton also involved defect classification. Individual click latencies and post-repair votes are absent. [Paper, §§III–IV](https://arxiv.org/html/2608.25933v1) · [Responses and protocol](https://github.com/Future-IQA/CO-AID/tree/9b172542adc3aa9bab65562af1d00cafe4e5c1a2)

## Repairing a known hole in a real photo

We recovered 216 Places365 validation originals matching Adobe's held-out filenames. We screened scene thumbnails for ordinary content, retained 154, and kept the 136 originals large enough for a 512 × 512 center crop. All passed an exterior match check, mean absolute RGB error ≤7 on the 0–255 scale outside the known hole. The test median was 1.98. Source IDs and photo hashes are unique. The 2022 and 2023 detector releases have matching inpainting split membership. Use 73 validation images to choose the automatic and point policies with lowest mean source distance, then score the 63 official test images. Source pixels enter alignment and evaluation only. Source fidelity is meaningful for reconstructing a missing background. The release mixes background filling and object removal, with the intended operation unrecorded per image. Multiple completions can be plausible. [Source photos](https://huggingface.co/datasets/dpdl-benchmark/Places365-Validation/tree/f11b9b3c7ddd678ba92fd6862296b0d42c8723bb) · [Protocol for generating holes](https://arxiv.org/pdf/2208.03357#page=16)

Every policy gets the same initial fill, known hole and at most one Big LaMa refill. Eight automatic policies include preserving the input, refilling the hole, using either released detector, averaging their maps, selecting the highest-scored 30% of the hole, and two point-centered variants. For a proxy click, sample **one pixel from the expert brush**, apply a mask covering the nearest 30% of hole pixels, and refill. The second variant also weights pixels by detector score. The 30% budget approximates the published mean defect-to-hole area of 29.67%. Four draws estimate the expected result of one click by averaging the four scores. All point arms reuse the expert's empty/nonempty bit (57/63 positive) in the matched comparisons. Each completed refill preserves every pixel outside its intervention mask. [Repair policies](repair.py) · [Inpainting model](https://github.com/advimman/lama)

| Held-out policy | LPIPS to source ↓ | RGB error inside hole ↓ |
|---|---:|---:|
| Initial fill | 0.08054 | 28.12 |
| Whole-hole refill, validation winner | **0.07491** | **24.28** |
| PAL 2022 predicted mask, best detector | 0.07959 | 26.04 |
| PAL 2023 predicted mask | 0.08049 | 27.36 |
| Full expert brush | 0.08044 | 26.68 |
| One brush-derived point, validation winner | 0.07997 | 27.47 |
| Uniform point in known hole, same presence bit and area | 0.07977 | 27.58 |

The point increased LPIPS relative to the whole-hole refill by **0.00506** (paired 95% interval **0.00334 to 0.00689**), and relative to PAL 2022 by **0.00038** (−0.00069 to 0.00157). Against the random point the difference was **+0.00020** (−0.00017 to 0.00054). The expert point increased repair-mask IoU with the expert brush from 0.302 to 0.375 compared with random. A click in the hole is a coarse geometric check. Every source brush was clipped to that hole during annotation processing, so the check cannot establish how often an unassisted visitor would correctly locate it. The comparison with random controls for both hole membership and the presence of a defect.

## Repairing at a genuine participant click

CO-AID covers fully generated images with no known hole. We selected ordinary object and scene prompts, assigned eight participants to a donor pool and **15 disjoint participants** to evaluation by fixed hash. Exactly 182 of 1,272 donor responses on 159 eligible images contained one local point and no global report. Of 113 images with a qualifying donor, take 64 by hash and choose one qualifying donor by hash using the donor pool alone. Remove three repeated stimuli and three cases after content review. The 58 retained image hashes are unique. Locations and inclusion are independent of the 15 evaluation raters' responses, conditional on the study's original participant screening. Results describe selected singletons. The recorded behavior includes choosing a reason and inspecting the image at leisure. [Selection code](clicks.py)

Place a 102 × 102 patch on a 512 × 512 version of each image, shifting it inward at edges. Compare the human click with the patch capturing maximum PAL 2023 probability, Qwen's proposed point, image center and points from other images. Of **870** separate judgments, **219** included at least one local click. The human-chosen patch contained an independent click on **79/219 (36.1%)**, PAL on **71/219 (32.4%)**, Qwen on **59/219 (26.9%)**, center on **47/219 (21.5%)**, and shuffled clicks on **10.5%** in expectation. Human minus PAL was **+3.65 pp [−7.28, 14.74]**. With all judgments included the rates were 79/870 and 71/870. These are agreements on the initial defect location.

We actually refilled each human, PAL and Qwen patch with Big LaMa. A separate Qwen pass judged pairs of complete outputs, blind to the target and source of the mark, reversing the order and averaging normalized A/B probabilities. For click versus PAL repair, the mean model score was **0.520 [0.498, 0.544]**, and for click repair versus unchanged it was **0.476 [0.458, 0.494]**. Only 17/58 click-versus-PAL choices had the same strict winner in both orders. In the Places study the point-versus-whole score was **0.469 [0.446, 0.492]**, with strict agreement in 17/63 cases. The positive control favored the source over the initial fill after order averaging on 59/63. These automated judgments exhibit position sensitivity. Big LaMa fills from surrounding texture and has limited ability to reconstruct an intended object. Actual human preference for the new repairs remains unmeasured. All intervals resample images 10,000 times, conditional on selected policies and raters. [Qwen prompt and scoring](judge.py) · [All controls](results.json)

The next decisive comparison would hold the editor and repair budget fixed, collect a first click or “looks fine” on a fresh fill, and have separate viewers compare its repair with the best automatic choice, allowing ties. Include whole-hole refill where the editor knows the hole. This directly tests final quality and the time to an unassisted mark.

## Reproduce

From this folder, use a fresh scratch directory. Frozen records contain measurements and model scores. The images, weights and original participant tables stay in the scratch area. [Local source and output inventory](/private/tmp/lab-first/editor-repair/STATUS.md)

```sh
scripts="$PWD"
cd "$(mktemp -d)"
for file in metrics qwen cotargets cojudge; do gzip -dc "$scripts/$file.jsonl.gz" >"$file.jsonl"; done
python3 "$scripts/analyze.py" --all >results.json
cmp results.json "$scripts/results.json"
```

For inference, start in another empty scratch directory. Use Python 3.12 and environments containing NumPy 2.5, PyArrow 26 and Pillow for preparation, torch 2.15, torchvision 0.29.2 and lpips 0.1.4 for PAL and Big LaMa, and mlx-vlm 0.7.12 with MLX 0.32.4 for Qwen. Set `QWEN` to the [pinned Qwen3.5-9B-MLX-4bit checkpoint](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631). The PAL 2023 TorchScript conversion substitutes CPU for traced CUDA constants and exposes pre-argmax logits. The pretrained Big LaMa export and input archives are hash-checked. Both studies use the same quality question, without model identities, prompts or annotation overlays.

```sh
python3 "$scripts/prepare.py"
python3 "$scripts/detect.py"
python3 "$scripts/repair.py" mps
python3 "$scripts/analyze.py" >result.json
python3 "$scripts/judge.py" "$QWEN"
python3 "$scripts/clicks.py"
python3 "$scripts/detect.py" --co
python3 "$scripts/judge.py" "$QWEN" --point
python3 "$scripts/repair.py" mps --co
python3 "$scripts/judge.py" "$QWEN" --co
python3 "$scripts/analyze.py" --all >results.json
```

Rebuilding the manifests from cached PAL sources and fresh CO-AID response tables reproduced both selections. For two Places cases the archived code reproduced all 25 policy scores, their saved images and Qwen judgments exactly. Repeating the CO-AID refills from the fixed points reproduced all 174 repairs byte-for-byte. All 58 source PNGs matched the authors’ repository blob hashes. Reanalysis of the frozen records reproduced the aggregate JSON byte-for-byte.
