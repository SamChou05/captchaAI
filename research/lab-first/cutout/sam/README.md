# One tap, four possible SAM masks

A tap fixes the point prompt for SAM 2.1 Tiny. We ran the frozen model on each recorded first tap to measure the quality of its usual mask and of its three alternatives. These arrays support a downstream experiment on which mask to return for a new visitor. The three source datasets contain 24,229 retained human taps on 495 object entries. The source study filtered the clicks. First-attempt completion rates, elapsed times and skips for a new widget remain open. [RClicks paper](https://arxiv.org/html/2410.11722v1), [public click data](https://github.com/emb-ai/rclicks/blob/HEAD/datasets/clicks.csv)

| Dataset | Human taps | Default, human | Default, center | Default, uniform | Default, learned | Best predicted score of three, human | Oracle of three, human |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GrabCut | 2,395 | 74.13 ± 20.60 | 77.92 | 66.26 | 74.35 | 74.43 | 92.74 |
| Berkeley | 4,859 | 74.69 ± 16.71 | 77.58 | 69.25 | 75.78 | 76.68 | 89.49 |
| DAVIS | 16,975 | 63.52 ± 18.10 | 67.53 | — | — | 64.41 | 80.25 |

The entries are mask intersection over union (IoU) in percent. We average over points within each object, then give each object equal weight. The ± column averages the within-object standard deviations over tap locations. All three default means, standard deviations and center-click means reproduce the **second** SAM 2.1 Hiera-T row in Table 12 to two decimals. The benchmark runner requests a single mask at a probability threshold of 0.5. SAM can use its best-scoring alternative when the dedicated mask is unstable. Its three-mask mode returns the three ambiguity candidates. The oracle uses the annotated target to choose the best of those candidates. [Published Table 12](https://arxiv.org/html/2410.11722v1), [runner](https://github.com/emb-ai/rclicks/blob/HEAD/run_base_user_sample.sh), [SAM wrapper](https://github.com/emb-ai/rclicks/blob/HEAD/isegm/isegm/model/is_sam2_model.py)

## Points and targets

The human samples preserve every `first` row for each dataset, including repeated coordinates. Every source image matches the stored width and height. Coordinates are integer (x, y) from the top left. Following the original loader, we clip both axes to the image. Only one tap changed, on DAVIS frame `010`, where x was −3. We use one positive point at a time. We resize the image to 1024 × 1024, transform the point to the same space, then upsample logits bilinearly to native size and threshold at zero. The GrabCut and Berkeley targets use values greater than 128 and exclude pixels equal to 128 from IoU. For DAVIS, a nonzero value in any decoded channel marks the target. [Click loader](https://github.com/emb-ai/rclicks/blob/HEAD/rclicks/rclicks/clickmap.py), [GrabCut loader](https://github.com/emb-ai/rclicks/blob/HEAD/isegm/isegm/data/datasets/grabcut.py), [DAVIS loader](https://github.com/emb-ai/rclicks/blob/HEAD/isegm/isegm/data/datasets/davis.py), [image transforms](https://github.com/facebookresearch/sam2/blob/main/sam2/utils/transforms.py)

The center is the first row-major maximum of the Euclidean distance transform with one pixel of background padding. Uniform locations use 32 draws with replacement from foreground pixels, seeded by a hash of dataset and object name. The learned locations use 128 draws from the released click simulator per object. The original paper’s learned means were 73.79 on GrabCut and 76.19 on Berkeley. Our draws and the paper’s draws differ. DAVIS is an external evaluation set for the selector, with real taps and centers. [Original center rule](https://github.com/emb-ai/rclicks/blob/HEAD/isegm/isegm/inference/clicker.py), [simulator samples](../simulator/points.jsonl)

## Grouping the external test

The 345 numbered DAVIS JPEGs map uniquely by CRC-32 and byte size to frames from 50 original videos, with 2–10 frames per video. All 345 corresponding binary masks match the original annotations pixel for pixel. The SHA-256 image sets for DAVIS and the two development datasets are disjoint. Use the sequence for a grouped bootstrap. Read `full_stem` as a string to retain the leading zeros. We obtained the mapping by fetching the archive directory and the 480p annotation block from the official ZIP. The supplied script accepts the complete ZIP. [Frame mapping](davis_sequences.csv), [DAVIS 2016 archive](https://davischallenge.org/davis2016/code.html), [development image grouping](../sources.csv)

## Reproduce

The preparation uses Python 3.12, NumPy 2.3.5, PyTorch 2.15.0, Transformers 4.57.6, OpenCV 5.0.0 and Pillow. Start in a working directory containing `rclicks-HEAD/datasets/clicks.csv` and `datasets/{GrabCut,Berkeley,DAVIS}` from the original release. Save the model’s `config.json` and `model.safetensors` in `sam2/`. The model is Apache 2.0. The checkpoint SHA-256 is checked before inference. [Dataset downloads](https://github.com/emb-ai/rclicks#datasets), [model files](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/main)

```sh
SAM_DIR=/path/to/research/lab-first/cutout/sam
python "$SAM_DIR/generate.py" --device mps
python "$SAM_DIR/generate.py" --device mps --learned "$SAM_DIR/../simulator/points.jsonl"
python "$SAM_DIR/generate.py" --device mps --davis
python "$SAM_DIR/summarize.py" sam/base.npz sam/learned.npz sam/DAVIS_test.npz
python "$SAM_DIR/map_davis.py" DAVIS-data.zip > sam/davis_sequences.csv
```

The default device is CPU. Use `--output sam/cpu_check --limit 2` for a four-object timing check. The loader checks model keys. It collects the three alternatives and the dynamic single mask from the same decoder pass, checking both against ordinary Transformers calls on the first uncached batch. It reuses each encoded image and repeated point predictions, then restores the original records. Per-object archives allow interrupted jobs to resume. Use a fresh output directory when changing inputs, model settings or device.

With two PyTorch CPU threads, 322 points on four objects took 20.39 seconds after loading the model and clicks, with an earlier concurrent run taking 29.39 seconds and yielding identical arrays. Across these points and four output choices the mean absolute CPU–MPS difference in IoU was 0.00000053 on the 0–1 scale, with maximum 0.000073. MPS took 123 seconds for the 12,204 base samples and 135 seconds for 19,200 learned samples. The resumed DAVIS run took 186 seconds with ten objects already cached. Timings include mask features and serialization.

## Output format

- `dataset, full_stem, source, row, x, y, w, h` identify the object and query. Source is `pc`, `mobile`, `center`, `uniform` or `learned`. Row is zero-based in the original CSV for human taps and zero-based within each object and source for synthetic taps.
- `iou` and `scores` are N × 3 arrays with measured and predicted IoU, respectively. `features` is N × 3 × 33. Candidate order follows SAM’s three-mask output. `single_iou`, `single_scores` and `single_features` cover the dedicated mask with its stability fallback. Feature names are stored in `feature_names`.
- `describe` uses only predicted masks, scores and point coordinates. Features include area, box, centroid, border coverage, clearance from the point along the horizontal and vertical axes, low-resolution mask stability, and overlap with the three ambiguity masks. Features for each ambiguity mask are independent of the dedicated mask. `overlap` alone receives the target when scoring predictions. The simulator and geometric controls receive the target to generate point locations.
- `base.npz` contains 7,254 real taps, 150 centers and 4,800 uniform samples. `learned.npz` contains 19,200 simulator samples. `DAVIS_test.npz` contains 16,975 real taps and 345 centers. The [summary](summary.json) also reports desktop and mobile separately. Raw benchmark media reside in the original distributions.
