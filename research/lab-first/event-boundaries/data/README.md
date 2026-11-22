# Does one person's action boundary help choose a video split?

On 2,097 held-out Kinetics-GEBD clips, adding the first action timestamp from one trained annotator increased agreement with another annotator from **28.22% to 29.64%**. A one-second bin retained about half the gain. A simulated 500 ms reporting delay erased it. This supports testing a retrospective split choice in a short clip. First-time viewers' timing and the resulting quality of edited segments remain open. [Results](results.json)

## What participants did

Facebook AI and NUS asked roughly 40 trained annotators to mark the dominant subject's transitions into meaningful substeps. They marked every transition with a timestamp or a range and a cause such as change of action, object or shot. Each trainee worked through five batches of 100 examples with feedback. The authors report **about five minutes per annotator per ten-second video**. The release has separate traces for three to five raters per video, with no stable worker identifiers across clips or response latencies. Recorded times measure location in the video. The public validation release has 18,815 clips. Its source IDs are disjoint from the released training set. The official benchmark excludes low-consistency clips and selects the best matching rater for each prediction. [Original study, §§3–4](https://openaccess.thecvf.com/content/ICCV2021/papers/Shou_Generic_Event_Boundary_Detection_A_Benchmark_for_Event_Segmentation_ICCV_2021_paper.pdf) · [Original annotations and preprocessing](https://github.com/StanLei52/GEBD/tree/5f7e722e0384f9877c75d116e1db72400d2bc58f/data/export)

A separate 2026 study tested **actual binary judgments** of 100 proposed boundaries, balanced by Gemini 2.5 Pro’s accept/reject decision. Ten people judged each candidate. Gemini ranked sixth among eleven judges by agreement with peers (κ 0.394, human mean 0.415). That comparison concerns a proposed split, whereas our replay asks how much location information one person contributes to selecting a split. [2026 paper, Table 3](https://arxiv.org/html/2611.16452v1)

## Replay and scoring

Take the central four seconds of each eligible clip. For the action task, keep raw **point** annotations explicitly labeled “Change of Action” from 0.3 to 3.7 seconds into the window. The donor supplies the earliest eligible timestamp, or absence. An absence can mean the rater marked a range or chose another cause. The generic sensitivity uses the official processed timestamps, including edits and midpoints of ranges. In both tasks the selector must choose one of 35 times at 100 ms intervals. Success means **another rater marked any eligible boundary within 300 ms of the chosen time**. Average over every other rater, rotate the donor, then weight clips equally. Absence in a target trace counts as a miss. This estimates agreement for a compulsory split. Its absolute rate depends on how often people mark a change.

| Task and cohort | Automatic | With first mark | Difference in percentage points, 95% CI |
|---|---:|---:|---:|
| Action, 2,097 test clips | 28.22% | 29.64% | +1.42 [0.76, 2.10] |
| Action, test donors with a point (57.5%) | 35.99% | 38.63% | +2.64 [1.59, 3.73] |
| All boundary types, same 2,097 clips | 54.87% | 56.46% | +1.59 [0.91, 2.31] |
| Action, 258 reserved videos, same fitted selector | 29.08% | 32.29% | +3.21 [0.94, 5.52] |
| Action, same 258, adding cross-fitted DiffGEBD | 26.25% | 31.29% | +5.03 [2.64, 7.61] |

- **Location matters.** In the 2,097-clip action test, reporting presence alone gave 28.31%, copying the donor's mark when available gave 27.91%, and supplying one of four one-second bins or absence gave 28.93% (+0.72 pp [0.07, 1.35]). Shifting positive marks at inference by +250 ms gave 29.00%, and +500 ms gave 26.47%. These are simulated quantization and lag, with the lag uncompensated. Viewers annotated the full clip. Their response to a cropped clip and their motor latency require measurement.
- **Disagreement can be informative.** Among positive donors, 55.2% marked a time over 600 ms from the automated choice. On these cases the automated choice reached 31.56%, copying the donor 31.23%, and combining the two 34.95% (+3.39 pp [1.66, 5.08]). Across all test clips, individual binary Brier error averaged over 35 candidate times fell from 0.13157 to 0.12921. Different raters can validly mark different steps.
- **The strongest baseline varies.** On the reserved videos DiffGEBD's raw maximum gave 24.10% for action. Including DiffGEBD features weakened the calibrated automatic selector. With a mark the DiffGEBD combination exceeded the stronger, original automatic selector by +2.20 pp [−0.14, 4.61]. The original selector with the mark performed best. A separate full-video benchmark check with the authors' best-rater metric gave F1@0.05 of 0.816 for CSN and 0.771 for the five-draw DiffGEBD mean on 252 eligible local videos.

## Data and model controls

We joined raw and processed GEBD annotations with DDM-Net scores on 7,414 sources in 158 ordinary activity categories. CSN scores are available for 7,413. We reviewed five thumbnails on each of 265 exact media filename matches, excluded three unboxing clips with visible shipping labels and dropped one media file with a frame-count mismatch (230 versus 240). We checked byte counts, SHA-256, frame counts, fps and presentation times on the remaining 261 videos. Three are too short for four-second replay. Screening of sources outside the media subset uses the activity category. [Pinned video mirror](https://huggingface.co/datasets/Mhara/kinetics400/tree/e82e8c9f3eb8781eaf2dfe4cbfbe5b742a6d04e0)

After requiring four seconds, a matching CSN frame count and DDM coverage, reserve the 258 eligible local videos. Split remaining source IDs by a fixed hash into 4,995 train and 2,097 test. The study includes all consistency levels. A pilot requiring DDM coverage through the final two frames gave +1.57 pp on 1,387 test clips. The final filter requires coverage through the decision window, since DDM samples every third frame. The split hash is unchanged. Public validation served the original authors for checkpoint selection. Here, “held out” describes the new calibration and evaluation split.

[compare.py](compare.py) fits histogram gradient boosting to predict other raters' support at each time using category, within-window time and local/global features of both specialists' full-video scores. Training uses one donor per clip chosen by hash, identical for every arm. The tap arm adds presence, signed distance and absolute distance to the first mark. The binned arm uses its bin midpoint. Raw DDM and CSN maxima achieve 21.69% and 24.30% on the broad action test. On the 258 videos, five additional source-grouped folds fit a smaller model to the broad predictions and DiffGEBD features. Intervals are 2,000 paired clip-bootstrap percentiles conditional on the fitted models. Rater-level clustering across videos is unavailable. The experiment measures marginal information on the **same clip**. [DDM-Net predictions](https://github.com/MCG-NJU/DDM#performance) · [EfficientGEBD release](https://github.com/Ziwei-Zheng/EfficientGEBD#testing-our-trained-model)

The CSN baseline is BasicGEBD CSN-152 L4 epoch 8 from the EfficientGEBD release, logged at 82.49% official validation F1. DiffGEBD uses the authors’ epoch 14 checkpoint, 100 uniformly sampled frames resized to 224 × 224, 32 DDIM steps, CFG 7 per the inference README, and five draws seeded by clip ID. We use their mean. The checkpoint matches the repository's single-map `DiffHead` with strict parameter loading. Its default `DiffHead_former` requires 125 additional keys and a different convolution shape. [download.py](download.py) selects the matching head, makes the timestep embedding device portable and skips the redundant ImageNet initialization. This local run uses direct MP4 decoding. The paper’s diversity experiment used CFG 0.6. [DiffGEBD paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Hwang_Generic_Event_Boundary_Detection_via_Denoising_Diffusion_ICCV_2025_paper.pdf) · [Pinned code and checkpoint instructions](https://github.com/JaejunHwang/DiffGEBD/tree/963ae17b74c45dc462e3ea53f39a331989fc247b)

## Reproduce

Start in this directory with Python 3.12, NumPy 2.5.4 and scikit-learn 1.9.1. The metadata download checks pinned source hashes and retrieves a single prediction file by byte range from the CSN archive. The frozen DiffGEBD predictions allow replay without decoding video.

```sh
scripts="$PWD"
scratch="$(mktemp -d)"
cd "$scratch"
python3 "$scripts/download.py"
python3 "$scripts/prepare.py"
gzip -dc "$scripts/diffgebd.jsonl.gz" >diffgebd.jsonl
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 "$scripts/compare.py" --diff >results.json
cmp results.json "$scripts/results.json"
```

For new inference, run `python3 "$scripts/download.py" --media` after preparing metadata, then `python3 "$scripts/infer.py" mps` in place of decompressing the frozen predictions. Use an empty output file for a fresh run, as inference resumes by ID. We used torch 2.15.0, torchvision 0.29.2, PyAV 19.0.2, yacs 0.1.8 and einops 0.8.2. `python3 "$scripts/benchmark.py"` runs the native scoring check with torch. Two newly inferred clips exactly reproduced all five draws and embeddings. A fresh metadata download and full analysis replay reproduced the aggregate results.

The [local handoff](/private/tmp/lab-first/event-boundaries/data/STATUS.md) documents `clips.jsonl` (per-rater raw and processed traces, DDM), `efficient.jsonl` (CSN curves), `available.json`, `videos/{id}.mp4`, `diffgebd.jsonl` (100 sample times, mean scores and five draws), and `embeddings/{id}.npy` (100 × 512 float16). Times are seconds from the first decoded frame. Media and participant annotations reside in the scratch directory.
