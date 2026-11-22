# Replay the study

Copy this folder to a scratch directory. The archive includes our frozen predictions, codes, a small DINO similarity matrix and the selected public event identifiers. Original frames and human point coordinates are fetched from the project explorer. The commands below need Python 3.12, requests, NumPy 2.3.5 and SciPy 1.18.1. All scoring runs offline after the first command. For fully offline setup, copy the 132 source manifests into `cache/gallery/<id>/manifest.json` from the original study cache in `/private/tmp/lab-first/affordance`. [Source explorer](https://egocontact.github.io/)

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python fetch.py --metadata
python compare.py --check
python transfer.py --check
python sensitivity.py --check
python budget.py --check
python verify.py
```

The first command verifies the source bytes against `gallery_hashes.json.gz`. The three JSONL prediction files identify events by their original ID. Coordinates in those files are fractions of image width and height. `compare.py` converts them to units of the full image diagonal for scoring. The per-event original thumb and index are read from the public manifests. The `object` tracker key is the foreground grid. In `assistance.json`, `corrected_grid` is the foreground-grid estimate plus the discrepancy between the supplied thumb and its own thumb forecast. `translated` moves the terminal pair together, anchored at the supplied thumb. `human` and `auto` are matched fitted combinations of candidate points, with one additional input in the human arm. The `selected` comparator chooses the most precise automatic method on the other four video folds. In `transfer.json`, `human` and `grid` are matched 32-label training arms with only precontact information at inference. Fractional counts are averages over 100 allocations. `verify.py` checks all source hashes, splits, independent geometry, raw hits, mutation of held-out labels and available features.

## Rebuild image and tracker predictions

Work in a separate scratch copy containing the Python files, `events.jsonl` and `gallery_hashes.json.gz`. The inference scripts resume from existing score JSONLs. Use an empty score directory for a new run. The public explorer supplies 132 manifests and 2,112 frames. The weights below are available under their respective terms. The workflow uses the original [Meta CoTracker3](https://github.com/facebookresearch/co-tracker), [DINOv2](https://huggingface.co/facebook/dinov2-small), [Allen AI MolmoPoint](https://huggingface.co/allenai/MolmoPoint-8B) and [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B), with 4-bit MLX conversions for the last two. The hosted source gallery uses 480-pixel-wide WebP frames. Its quality can differ from the full-resolution videos used by the original annotators. Access to the full benchmark is separate from the public gallery.

```sh
export PYTHONPATH=.
python fetch.py
python still.py
mkdir -p cache/co-tracker-main
curl -fsSL https://codeload.github.com/facebookresearch/co-tracker/tar.gz/82e02e8029753ad4ef13cf06be7f4fc5facdda4d -o cache/track.tar.gz
tar -xf cache/track.tar.gz --strip-components=1 -C cache/co-tracker-main
hf download facebook/cotracker3 scaled_offline.pth --revision bf55ea50d4390e1820a267f131cd6587240fb2c5 --local-dir cache/track
hf download facebook/dinov2-small config.json model.safetensors --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 --local-dir cache/dino
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir cache/qwen
hf download mlx-community/MolmoPoint-8B-4bit --revision 9bab196f867ceedecdb1eab071395bfedcd62538 --local-dir cache/molmo
python track.py --device mps
python still.py --dino cache/dino
python still.py --qwen cache/qwen
python molmo.py
python transfer.py --export
python compare.py
python transfer.py
python sensitivity.py
python budget.py
python verify.py
```

Use Pillow 12.3.0 for constructing the pre-contact crop around the annotated object rectangle. CoTracker used PyTorch 2.15, OpenCV 5.0.0.93, NumPy and an Apple GPU. The checkpoint SHA-256 is `2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834`. The supplied demo contact seeds backward tracking. Forward tracking uses the object grid plus a scene grid, and fits an inverse 2D similarity transform with RANSAC. DINOv2 used PyTorch 2.15 with Transformers 5.2 on CPU. The Qwen and MolmoPoint runs used a separate MLX-VLM 0.7.12 environment on Apple Silicon. They see a 336×336 target-centered crop and the observed intent. The precise prompts and coordinate conversion are in `still.py` and `molmo.py`. The output JSONLs record their unparsed answers as well. Every response parsed successfully. Varying the device, kernels or image decoder can shift numerical outputs. The saved predictions support deterministic scoring. A clean copy ran the metadata fetch and all four analyses plus verification.
