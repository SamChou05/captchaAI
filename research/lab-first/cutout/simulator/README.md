# First clicks from the published RClicks simulator

[points.jsonl](points.jsonl) contains **128 independent draws per object** for all 50 GrabCut and 100 Berkeley objects. Each row identifies the dataset and the authors' `full_stem`, and gives integer `[x, y]` points measured from the top left in the source image. The draws use the full distribution over the target foreground, with replacement. The per-object mode, continuous mean, image dimensions and validation metrics are in [metrics.jsonl](metrics.jsonl).

The model takes an RGB image and a known foreground mask, making it suitable for a lab replaying interactions on labeled images. The authors trained the simulator on human clicks from TETRIS. Here we used the released weights as supplied. The mask identifies the intended object, and on the first click it also supplies the entire remaining error. Human clicks for these two datasets enter only when checking the output. A visitor solving a cutout-identification game has a different view of the target. [RClicks paper, §4](https://arxiv.org/html/2410.11722v1) · [Original simulator](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/rclicks/rclicks/nets.py)

## Validation against the release

We compared each object's normalized scanpath saliency (NSS) and mean probability at the observed human clicks (PDE) with the published values. The largest relative difference in either metric, across all 150 objects, was **0.0456%**. The following are means giving each object equal weight. [Per-object comparisons](metrics.jsonl) · [Errors and correlations](summary.json) · [GrabCut reference](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/experiments/eval_cm/GrabCut_per_image.csv) · [Berkeley reference](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/experiments/eval_cm/Berkeley_per_image.csv)

| Dataset | Objects | Human first clicks | NSS, replay / published | PDE, replay / published |
|---|---:|---:|---:|---:|
| GrabCut | 50 | 2,395 | 6.371215 / 6.371162 | 0.000240355 / 0.000240365 |
| Berkeley | 100 | 4,859 | 7.768119 / 7.768178 | 0.000540088 / 0.000540086 |

The authors use two forms of the heatmap. For NSS and PDE, they rescale the unpadded scores to [0, 1] and normalize over all pixels. For segmentation replay, they take the scores immediately after unpadding, multiply by the error mask, and normalize. We use the second path for the points, with the entire probability mass available for sampling. We used NumPy's seed 42 and sorted stems. Every one of the 19,200 points landed inside its foreground. We reproduced the draws exactly from the locally retained maps. The expected coordinate may fall outside a nonconvex foreground. [Sampling path](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/isegm/isegm/inference/clicker.py) · [Metric path](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/rclicks/rclicks/clicksim.py) · [Metric formulas](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/scripts/evaluate_click_models.py)

There are 96 distinct source image byte hashes in Berkeley. Seventeen images appear in both datasets, leaving 129 distinct hashes across the 150 objects. Grouping by the RGB file's hash keeps these identical images together in downstream train/test splits.

## Reproduction

Run `python -B verify.py` with NumPy from this directory to check the coordinate bounds and recompute the metric summary. To rebuild all predictions, obtain the pinned source, the two datasets and `clickability_model.pth` from the release. We verified the ZIP entry's CRC32 and the script checks the extracted checkpoint's SHA-256. Paths in the example assume the two dataset folders are directly under the `datasets` directory. [Source and data instructions](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/README.md) · [Checkpoint archive](https://drive.google.com/file/d/1bOgTrkwbnW4GnIQUr9lIY9zNmGRKvdbB/view)

```sh
python -B infer.py --weights /path/to/clickability_model.pth --repo /path/to/rclicks --datasets /path/to/datasets --out /path/to/results
python -B verify.py --dir /path/to/results --maps /path/to/results/heatmaps.npz
```

The CPU implementation runs with Python 3.12, PyTorch 2.8.0, NumPy 2.5.4 and OpenCV 5.0.0. It took 135 s with two PyTorch threads on an M5 Max. It implements the released MSCAN‑B backbone, mask features and LightHamHead using PyTorch operations. The 416-pixel letterboxing, image normalization and output interpolation follow the reference pipeline. Full maps live locally in `/private/tmp/lab-first/rclicks/cm/`. Both archives use `dataset/stem` keys and float32 arrays of shape `(height, width)`. `heatmaps.npz` contains foreground sampling probabilities and `raw_heatmaps.npz` contains unpadded scores. [Backbone](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/mmsegmentation/mmseg/models/backbones/mscan.py) · [Head](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/mmsegmentation/mmseg/models/decode_heads/ham_head.py) · [Image preprocessing](https://github.com/emb-ai/rclicks/blob/e20bf7636198545331a9d383b77e42107e97ea09/rclicks/rclicks/utils.py) · [Licenses](LICENSES.txt)
