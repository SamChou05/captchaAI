# Reproducing the emphasis study

## Offline replay

From this folder, with Python 3.12, NumPy 2.3.5 and SciPy 1.18.1, run

```sh
export PYTHONPATH=. VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analyze.py
python analyze.py --strong
python analyze.py --strong --hold-model --quick
python analyze.py --strong --mode strict
python easy.py
python robustness.py
```

The scripts print JSON. The main metric is `results.short.methods.METHOD.selected_command_hit`. Triples contain the point estimate, lower and upper paired 95% bounds. Arrays in `robustness.py` use Bayesian weights on both evaluation raters and scripts with fits held fixed. Other cleaning options are `--mode blanks` and `--mode drop_worker`. `--quick` skips extra fits. The baseline names `whi_absolute` and `empha_absolute` use the strength assigned directly to the requested word. `specialist_labels256` uses an equal mixture of per-detector softmax distributions, with an added zero logit for no lexical choice. WhiStress uses its token margin, EmphaClass and Northwestern use logits of per-word probabilities. `tempered_labels256` divides WhiStress and EmphaClass logits by three before mixing. `z6` standardizes absolute scores across the three candidate takes of the requested word for each detector, relative word duration, energy and median pitch, and averages the six. The model estimates the listener vote distribution using a shared linear function of each option’s features, followed by softmax over the seven options. Training minimizes summed cross entropy plus 2.5 times the squared coefficient norm, with no hyperparameter tuning. The original and exploratory analyses are distinguished in [the plan](PLAN.md).

The 388 KiB `records.npz` has SHA-256 `edda220befb246a3402175e7baf5e8f3cf4f3c494b8eb8fdd16bfb4f36ec4d0d`. It stores all 10,811 original response rows as anonymous clip, worker and answer indices. Codes 0–5 mean word positions, 6 unclear, 7 no perceived emphasis and 8 blank. It includes grouping fields, duration, alignment success, ASR character error rate, detector scores and pitch features for all 1,440 clips. The worker index is assigned by sorting the 27 published anonymous IDs. The `cohort` field contains assignment coverage and is used for splitting. The release terms for [E-VOC](https://huggingface.co/datasets/wizzzzzzzzz/E-VOC) are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution goes to Yi-Cheng Lin, Huang-Cheng Chou, Tzu-Chieh Wei, Kuan-Yu Chen and Hung-yi Lee. The [EmphaClass checkpoint](https://github.com/facebookresearch/emphassess) has CC BY-NC 4.0 terms. Audio and weights are sourced separately. These results are research measurements.

## Rebuilding from original waveforms

Copy the contents of `prepare/` into an empty working directory and run from that directory. Use Python 3.12, requests, huggingface_hub, NumPy, soundfile, soxr, torch, torchaudio, transformers 4.52.3, librosa, and praat-parselmouth 0.4.7. WhiStress and EmphaClass were run on Apple MPS with torch 2.15.0. The Northwestern inference uses emphases 0.0.2 and pypar, which can use their own environment. CPU fallback and dependency versions may produce small numerical differences. `fetch_evoc.py` downloads the CSV and validates its digest, then validates the 1,440 waveforms against the pinned repository hashes.

```sh
python fetch_evoc.py
mkdir -p checkpoints/emphaclass
curl -fL https://dl.fbaipublicfiles.com/speech_expressivity_evaluation/EmphAssess/EmphaClass/EmphaClass-en.tar.gz -o detector.tar.gz
tar xzf detector.tar.gz -C checkpoints/emphaclass
curl -fL https://codeload.github.com/slp-rl/WhiStress/zip/bb8921f5135cad86eef27313b3e04ab790f37948 -o whi.zip
unzip -q whi.zip
curl -fL https://codeload.github.com/interactiveaudiolab/emphases/zip/25de3cbc7896c67d1925149efb427abd0d27f4da -o nw.zip
unzip -q nw.zip
mv emphases-25de3cbc7896c67d1925149efb427abd0d27f4da emphases-main
python - <<'PY'
from huggingface_hub import snapshot_download
for target, model, rev in [
    ("align","facebook/wav2vec2-base-960h","22aad52d435eb6dbaf354bdad9b0da84ce7d6156"),
    ("whisper","openai/whisper-small.en","e8727524f962ee844a7319d92be39ac1bd25655a"),
    ("whistress","slprl/WhiStress","3641786c97df31786d2ae17bb9307f7776cf7138"),
]:
    snapshot_download(model,revision=rev,local_dir=f"checkpoints/{target}",
                      allow_patterns=["*.json","*.txt","model.safetensors","*.pt"])
PY
export PYTHONPATH=.:WhiStress-bb8921f5135cad86eef27313b3e04ab790f37948
python score_whi.py
python score_empha.py
python acoustics.py
python score_nwu.py
python pack.py
```

`score_whi.py` uses the published layers and model weights, the known script, the authors’ one-token shift and maximum subtoken margin to score each word. `score_empha.py` aligns the script with wav2vec2-base-960h by Viterbi CTC, then pools EmphaClass probabilities over the interval from the first to last aligned character of each word. The stored five features per word are mean probability, maximum probability, fraction above 0.5, word interval as a fraction of clip length, and mean square amplitude. `acoustics.py` extracts within-word median log pitch relative to utterance median and the 10th–90th percentile spread. `score_nwu.py` uses the authors’ convolutional model, with contiguous word spans split at the midpoints between CTC-aligned words. Different alignments can change which word a detector selects. The character error rate of the CTC transcript defines the exact-transcript subset and measures ASR agreement. Ground-truth auditing of what was spoken requires human transcription.

The original run used the exact local EmphaClass and alignment weights already downloaded by a companion study, with SHA-256 `13faf10c6e06533c792821197f899700efbafbb1327dbaafcc913d0f7b9d5054` and `8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a`, respectively. Northwestern checkpoint SHA-256 `c614c5e4e45a088a858a96f0530c0663d9f9f60fbbfe9bad119a166e3f801bf1`. To replay analyses with rebuilt data, copy the top-level analysis scripts next to the regenerated `records.npz`. The raw-row, clip and group counts should match. All original per-clip scores and labels were aligned by exact relative file path. The original and expanded analysis, outlier examples and two-way bootstrap were replayed from the archived features.
