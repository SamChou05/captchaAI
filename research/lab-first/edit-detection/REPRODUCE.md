# Reproduce the photo-edit study

Run the commands from this directory using Python 3.12. We used NumPy 2.3.5, SciPy 1.18.1, PyTorch 2.15.0, Pillow 13.0.0 and openpyxl 3.1.5. The external inputs are the 2022 Nightingale et al. object-edit photos and response workbook, the PAL4Inpaint subset and checkpoint, and the TruFor implementation and weights. Adobe limits use to noncommercial research and prohibits redistribution. The archive here contains analysis code, model point predictions and aggregate results. Source images, the respondent workbook and model weights stay in scratch space. [Warwick materials and data](https://osf.io/dhxvr/) · [Adobe release](https://github.com/owenzlz/PAL4Inpaint/tree/e8cadf0105e78ea74a154c91c9ed7d092d06c3f5) · [Adobe terms](https://github.com/owenzlz/PAL4Inpaint/blob/main/LICENSE.txt) · [TruFor release and terms](https://github.com/grip-unina/TruFor/tree/ae54475df6f41a491d7615100feb19263dec13f7)

```sh
D=/private/tmp/lab-first/edit-detection
export PYTHONDONTWRITEBYTECODE=1
python fetch.py "$D"
python timing.py "$D" > "$D/check-timing.json"
python score.py "$D" . > "$D/check-points.json"
python adobe.py "$D" > "$D/check-adobe.json"
diff timing-result.json "$D/check-timing.json"
diff point-result.json "$D/check-points.json"
diff adobe-result.json "$D/check-adobe.json"
```

The fetcher checks [SHA-256 digests](SHA256SUMS) before extracting files and reuses matching local copies. It uses curl, tar and unzip. A new download is about 1.6 GB. Timing reads four Add_Sub columns and the tutorial condition. The timing output's total is the sum of the recorded detection and location times. The workbook omits a separate duration for the confidence question. The score script joins the archived points by filename to the source masks. The transfer script reruns Adobe's model on CPU with two threads, fits the tile calibration on validation data, and scores all 243 selected test images. Floating-point outputs can vary slightly across platforms.

## Recompute the points

TruFor additionally uses timm 1.0.31, yacs 0.1.8 and PyYAML 6.0.3. We take the maximum of the location probability map at the original resolution. PAL4Inpaint uses its published RGB normalization and maximum defect probability, resizing the rectangular Warwick images to 512×512. Each point is the center of its peak pixel. Qwen sees the image with its longest side capped at 768 pixels and predicts one pair of integer coordinates normalized to 0–1000. Greedy decoding, 24 tokens, thinking disabled. The prompt in [predict.py](predict.py) is identical across the two datasets. The 64-photo subset uses seed 3001 on sorted ordinary PAL4Inpaint test filenames. The full comparison script uses the same two specialists and Qwen on exactly those 64 and the six Warwick images. None receives a reference image, edit key, source filename or painted mask as model input. [Adobe inference](https://github.com/owenzlz/PAL4Inpaint/blob/main/pal4inpaint.py) · [TruFor inference](https://github.com/grip-unina/TruFor/blob/main/TruFor_train_test/test.py)

```sh
PYTHONPATH=".:$D/TruFor_train_test" python predict.py "$D" > "$D/check-specialist.jsonl"
diff specialist.jsonl "$D/check-specialist.jsonl"
```

The local Apple Silicon Qwen run used MLX 0.32.4, mlx-vlm 0.7.12, Transformers 5.23.0 and an existing cached checkpoint. We verified both local safetensors shards against the SHA-256 digests published for the linked checkpoint revision. [Qwen3.5-9B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

```sh
Q=/private/tmp/lab-first/video/qwen
HF_HUB_OFFLINE=1 PYTHONPATH=. python predict.py "$D" "$Q" > "$D/check-qwen.jsonl"
diff qwen-points.jsonl "$D/check-qwen.jsonl"
```

The six [contextual Codex guesses](codex.json) are manually recorded pixel coordinates on 640×426 versions of A5 through F5. They were made from a 2×3 montage before computing the pixel differences. This reader had prior study context and knew the edit family. Re-scoring these archived points is deterministic. The model version for that reading was unrecorded.

A second run of the archived scripts reproduced both model point files and all three aggregate result files byte for byte. A separate pandas read reconciled both groups' sample sizes, hit counts, fast hit counts and median grid times. Ruff lint and formatting checks passed.
