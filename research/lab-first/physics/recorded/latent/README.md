# Visual controls for the recorded physics comparisons

`scores.json` maps numeric video IDs as strings to seven numeric features. The 264 triples in the [extended manifest](../extended/cases.json) link **185 generated clips** to **37 recordings**, five generated clips per recording. There is one row for every clip, including the recordings matched to themselves. Lookup for either generated candidate is `scores[str(uid)]`. The model and motion metrics see video pixels and reference associations. All features are oriented so larger values indicate greater predictability or similarity. The controls are uncalibrated. Human judgments play no part in their computation. [Media source](https://huggingface.co/datasets/Rapidata/image-to-video-physics-human-feedback-benchmark)

| Field | Calculation |
|---|---|
| `wmreward` | Mean predicted-future cosine similarity across five V-JEPA2-H windows. This is one minus latent surprise. It uses only the scored clip. |
| `latent_reference` | Cosine similarity between the flattened, spatially pooled representations of the generated and recorded clips. |
| `latent_reference_motion` | Same comparison after subtracting each clip’s first time step from its own representation at every time step. |
| `spatial_iou` | Intersection over union (IoU) of pixels that moved at any sampled time in the two clips. |
| `temporal_iou` | Mean of the 50 framewise mask IoUs at corresponding times. Empty unions receive 1. |
| `weighted_spatial_iou` | Sum of pixelwise minima divided by sum of maxima for motion occupancy over time. |
| `physics_iq_motion` | Unweighted mean of the preceding three IoUs, an approximate one-reference motion score. |

**V-JEPA2-H.** We reused the adjacent study’s frame extraction, model, window and cosine functions. PyAV decodes the original MP4. Select 49 indices with `linspace(0, frame_count−1, 49, dtype=int)`, resize each RGB frame to 256 × 256 with Pillow bilinear interpolation and normalize with ImageNet statistics. In each 16-frame window starting at indices 0, 8, 16, 24 and 32, encode the first eight frames and predict the last eight. Compare predictions to the corresponding tokens from the complete window using channel-wise layer normalization and mean cosine. Index 48 is outside the last window. The five-window score exactly follows the adjacent configuration. The published WMReward demo defaults to ViT-g and stride two. The model here uses the frozen Hugging Face ViT-H checkpoint with float16 SDPA on Apple MPS, with float32 normalization and cosine. [Checkpoint](https://huggingface.co/facebook/vjepa2-vith-fpc64-256/tree/b5eac8703e3efdc1547fbb6ddfbeb133dc0bdee5) · [WMReward objective](https://github.com/facebookresearch/WMReward/blob/main/utils.py) · [Demo defaults](https://github.com/facebookresearch/WMReward/blob/main/compute_wmreward.py)

**Reference match.** Select 16 uniformly spaced frames from the 49, including the last frame. Layer-normalize the encoder output and average patches in four spatial quadrants per temporal token. Cache the (8, 2, 2, 1280) array in float16 and compute flattened cosine in float32. The first-step-subtracted version reduces the contribution of static scene content. Similarity to a recording can penalize a plausible alternative trajectory. A predictable static clip can also have high WMReward.

**Motion overlap.** Sample frames nearest 0.0, 0.1, …, 4.9 seconds at each clip’s native frame rate. At native resolution, blur grayscale frames with a 5 × 5 Gaussian, update an exponential background with weight 0.3 and threshold absolute differences above 10 gray levels. Apply 5 × 5 opening and closing. Resize the masks bilinearly to 320 × 180 and threshold above 127. The first mask is empty. This follows Physics-IQ’s mask operations and three overlap definitions. Our approximation fixes a common 10 fps, works in memory, and uses one reference. The official benchmark also uses pixel MSE, a second recording and normalization for natural variation. The composite here describes motion overlap. [Physics-IQ implementation](https://github.com/google-deepmind/physics-IQ-benchmark/tree/3aa11416b94e32723a7eda6719a58193d90138f9/physiq)

## Reproduce

Use the [parent media preparation](../README.md) to populate `MEDIA/videos/{uid}.mp4` for the recordings and `MEDIA/extended/videos/{uid}.mp4` for the generations. `compute.py` reads the association and SHA-256 manifests from this repository. Supply the local checkpoint directory containing `config.json` and `model.safetensors` from the pinned model above. The weight digest is `ad0d49df6565ffeb7f837023ee149e27362d24c06332fa4a504e169d86b16eb0`. We used Python 3.12, PyAV 19.0.2, PyTorch 2.15.0, Transformers 5.23.0, OpenCV 5.0.0, Pillow and NumPy. Use a fresh cache for an independent rerun. The script needs about 2 GB for decoded frames.

```sh
python3 -B compute.py \
  --media /private/tmp/lab-first/physics-real \
  --checkpoint /private/tmp/lab-first/physics/jepah \
  --cache /private/tmp/lab-first/physics-real/latent-control \
  --reuse /private/tmp/lab-first/physics
```

`--reuse` is optional. It links existing frame, latent and window arrays after verifying identical MP4 hashes. In the original run 51 clips had cached pooled features, including 14 generated and all 37 recorded. Nine generated clips had all five window scores. We computed 171 new pooled descriptors and 1,065 new window similarities. The original run imported the adjacent helpers directly. `backend.py` preserves just those functions, with the checkpoint directory supplied as an argument. `references.json` in the output cache maps each UID to its reference UID.

All 14 reused generated reference matches and nine reused WMReward values equaled the adjacent study exactly. Recomputing a reused clip (4682) and a new clip (5827) through the archived functions reproduced their frames, five windows and pooled arrays byte-for-byte. For clip 5827 the three IoUs matched the official metric functions on identical masks within 10⁻¹². The records and checkpoint are external to this archive.

The archived script reproduced the full score file byte-for-byte with the two recomputed latent cases above, the remaining cached latents and fresh motion masks for all 222 clips. The final SHA-256 is `fe03a9ef46d7000286ea4daf63d341904ac5397e7619c053303d49e46814929e`. All seven fields are finite on every clip. For recording 3623 the motion mask is empty throughout, giving a composite score of 1 for three equally static masks (4734, 6861, 1275). This illustrates the effect of the empty-union convention. GPU inference took 24.6 minutes under concurrent load.
