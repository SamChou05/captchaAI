# Scoring local clips with PhyProbe

The pinned release is cached in `/private/tmp/lab-first/physics`. The official head SHA-256 is `09f167dac9c2d09826755bd3d8ac89730ee33c801abc71788aa12502cf14a569`. The PE-Core-G14 checkpoint is `516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f`. We matched both against their pinned Hugging Face manifests. For a fresh scratch copy use `python3 source.py probe` with huggingface-hub installed. Inference requires PyTorch, NumPy, timm, einops and PyAV.

From any working directory on this machine, substitute a flat folder of MP4 files or a JSON object mapping clip ID to an absolute path or a path relative to the manifest file. The scorer uses the Mac GPU, which needs normal GPU access outside the restricted sandbox.

```sh
pp_dir=/private/tmp/lab-first/physics
pp_python=/private/tmp/perceptual-baseline/check-env/bin/python
PYTHONPATH="$pp_dir/pe-deps" "$pp_python" "$pp_dir/probe.py" /path/to/manifest.json output_dir --frames 8 --size 224
```

The two flags in the example select a faster approximation to the published model. Omitting those flags uses all 48 frames at 480 × 480. The authors resample to 16 fps and then select the requested number of frames uniformly across the available duration, or repeat the last frame for a short clip. Our implementation uses PyAV for decoding and the authors' exact letterbox conversion, pretrained PE-Core-G14 visual architecture and weights in bfloat16, and a float32 three-layer MLP head on the 3,840 pooled features. Increase or decrease the frame budget or spatial size by using a separate output folder. The model encodes frames independently without temporal positions. The mean, SD and maximum capture frame content and variation. Consequently, permuting the already selected frames leaves the prediction invariant, even when that would make the motion physically impossible.

Each output `ID.npz` contains float32 `features` (3840 dimensions, mean SD max), `raw` (unclipped violation score), `score` (clipped to [0,1], lower is more plausible), `size`, `indices` and the path to the video. The 3,840-dimensional features precede any human-label learning in PhyProbe. The released head incorporates the training splits of both VideoPhy-2 and VideoFeedback2. The pretraining may introduce other priors. The learned judge has seen some videos from benchmarks using these training splits. Repeat the same command to resume existing output files.

[Source code](https://github.com/vinesmsuic/PhyProbe/tree/f2457b78e5169d695ec2d6c3acc9f4d7ef37cd3a) · [Encoder code](https://github.com/facebookresearch/perception_models/tree/3e352cca660658d4b5c90f42a7808b11469e4c66/core/vision_encoder) · [Encoder weights](https://huggingface.co/facebook/PE-Core-G14-448/tree/a6046680086f67d1f24d4b465a240de0578dfc0b) · [Head](https://huggingface.co/vinesmsuic/PhyProbe/tree/ae47db51784d5c5d11d5757db1887aef0b593c2c) · [Table 9](https://arxiv.org/html/2609.38377v2#A1.T9)

## Results on the sibling-selection task

On the Mac GPU, scoring all 353 clips with eight frames at 224 px took 527 seconds. Scoring 16 of these at 48 frames and 480 px took 549 seconds, and four frames at 480 px took 70 seconds. These timings include loading the model and concurrent use of the machine. Eight random sibling pairs were selected before running PhyProbe. Their order agrees with the default in 8/8 pairs at 8×224, but the absolute scores differ substantially, with Pearson r = 0.20 and MAE = 0.173. A follow-up at 4×480 better preserves absolute scores (r = 0.96, MAE = 0.033) while preserving 5/8 orders. Full-frame evaluation of the entire sample is open. Use the following commands from the scratch copy after obtaining the files and running WMReward. [Validation](densecheck.json) · [Subset scores](dense-scores.json)

```sh
python3 probe.py probewanted.json probe8 --frames 8 --size 224
python3 probe.py probedense.json probedense
python3 probe.py probedense.json probe4 --frames 4 --size 480
python3 densecheck.py --extract
python3 adapt.py --export latent
python3 adapt.py --export probe8
python3 adapt.py
python3 calibration.py
```

The compact numeric inputs are `latent-summary.npz` and `probe8-summary.npz`. For each model `gram` is the inner-product matrix of 236 feature differences, one for each candidate-versus-C comparison, in interleaved A, B order across 118 cases. The learner trains either directly on the original matchups or on differences of two ratings against common opponent C. The target is a selection on a new case. Unit-length difference vectors and ridge penalty 1 are fixed. The field `diff` contains the direct score difference on each matchup. For PhyProbe, lower is more plausible. Training-prompt subsampling and hypergeometric vote sampling use 200 draws, following the original grouped splits. Only the models' predicted quality is used on test items. The student uses the raw PE-Core or V-JEPA2 visual representation. The calibration analysis integrates the exact probabilities from sampling without replacement. It fits a nonnegative linear function of the prior's signed margin percentile and the extra vote or votes, on training prompts. A one-tap version chooses the queried candidate at random. Additional teacher comparisons use the same two alternatives. All intervals are paired by prompt cluster.
