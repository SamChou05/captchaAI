# Reproduce the synthetic listening experiments

The numerical replays need Python 3.12, NumPy 2.5.4 and SciPy 1.18.1. They use the recorded model outputs and the original categorical votes encoded as anonymous numeric columns. The source dataset contains participant pseudonyms. Acoustic arrays are derived from synthetic recordings. From this directory, run `PYTHON=/path/to/python bash replay.sh` to compare all 13 result files byte-for-byte. Replays use a single BLAS thread. Numeric libraries on other platforms can introduce floating-point differences. [E‑VOC study](README.md) · [EmoNet‑Voice study](emonet/README.md)

## Analysis choices

- E‑VOC category splits listeners by assignment block using a fixed hash of the pseudonym. A rater belongs to the same donor/evaluation partition across all items. A five-person block contributes three donors, and the 17-person block contributes nine. Some individual ratings are missing. The separate intensity study chooses a partition using only coverage metadata, to keep at least one rater from both panels on each item. We retain the first stored submission per listener and clip. On Task 5, 185 records repeat a listener×clip, with 33 clip×listener combinations having differing answers. Task 1 is a secondary endpoint on the same stimuli, excluding listeners shared with Task 5.
- Within each system we hold out an entire sentence, then train on 128 randomly chosen other clips with one uniformly sampled donor response apiece. We sample 32 matched training sets. The category learner is a ridge model of the seven possible responses. Its normalized linear kernel uses emotion2vec+ embeddings plus teacher probabilities. The GPT extension includes VoiceCLAP embeddings and Qwen3‑Omni scores. The matched automated labels are the equal mean of all categorical teacher probabilities. We compare source directions and specialist scores directly. The desired-category score is extracted from the predicted distribution to choose among three samples. Ties are shared. A separate conditional kernel predicts binary recognition, given the desired style. Intensity uses the same method with six responses. Two expert grade proxies in that study are derived from emotion2vec+ target probability and VoiceCLAP grade divided by four, mapped onto five grades using binomial mass. The audio language models answer the intensity question directly.
- To incorporate a new vote on a candidate after using all historical donor votes on other sentences, estimate within-group residual variance on inner held-out sentences after removing sampling noise. Shrink observed responses toward the historical prediction by the estimated signal-to-noise ratio. We calculate expectations over all candidate vote outcomes, and include a fixed 20% blend as a check. The separate control policy chooses an instruction before seeing the new sentence’s audio, fitting a response table across emotion, template and degree using 128 historical judgments. Source candidate labels were elicited separately. Our reranking metrics measure the expected outcome of delivering one clip. A/B listener choices would require their own study.
- E‑VOC intervals use 2,000 paired draws. We resample the six sentences and apply independent exponential weights to evaluation listeners across all their clips. They are conditional on the training panel and fits. Repartitioning listeners 16 times is a separate sensitivity check. For ordered intensity, Unclear is a separate category and fails both the desired-grade and strong-expression outcomes.
- EmoNet has three folds stratified by style and grouped by original filename stem. The requested target is known. The expert partition with best coverage uses experts 1/2/3 for training and 4/5/6 for evaluation. Use 64 training draws. The kernel combines VoiceCLAP features, category, duration, a historically calibrated specialist score and both generalist scores. The historical model fits long clips on donor labels with style-specific calibration. Label formats include ordinal, present vs absent and strong vs other. Curation compares all same-style pairs in the same fold and weights styles equally. Evaluation uses the other experts’ mean grade. Intervals reweight the test experts and resample styles, conditional on observed labels and model fits. The sampling rule for third and fourth ratings affects the observed set. Bounds enumerate all possible first pairs and third judges, with each member of an initial pair equally likely to supply the key. The residual analysis trains on other stems and excludes the target expert from all training roles. Additional rubric details and source limitations are in the [EmoNet report](emonet/README.md).

## Rebuild the inputs

Use a scratch directory with copies of the scripts and the `intensity/` and `emonet/` subdirectories. The full rebuild uses audio, models and GPU resources. No waveform is needed for the numerical replay. The E‑VOC dataset card lists CC BY 4.0, while the authors point to the original service terms for generated media. The EmoNet benchmark card lists CC BY 4.0. Consult each model card for its terms. [E‑VOC release](https://huggingface.co/datasets/wizzzzzzzzz/E-VOC/tree/5098f7f6234f4502df696987b4569f96738c3da6) · [E‑VOC media terms](https://github.com/ag027592/Do-You-Hear-What-I-Mean/blob/main/MEDIA_AND_DATA_LICENSE.md) · [EmoNet release](https://huggingface.co/datasets/t1a5anu-anon/emonet-voice-bench/tree/c0067f7b2c1b303d77394b42c09836f7be84932c)

Set `shared` to the absolute directory containing the [sibling audio runner](../speech/emphasis-generalist/score.py). Download the pinned versions of the generalists into `gemma` and `qwen` and set `gemma_model` and `qwen_model` to those absolute paths. Local inference used mlx-vlm 0.7.12, MLX on Apple Silicon, a 512 MiB cache and one GPU job at a time. Each model received only the waveform and task, with the named style for intensity. We used softmax over the offered single-digit answer tokens. The input was mono 16 kHz. E‑VOC audio uses SciPy resampling as in the sibling runner. For EmoNet, PyAV decodes each complete short file. [Gemma 4 12B](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) · [Qwen3‑Omni 30B A3B](https://huggingface.co/mlx-community/Qwen3-Omni-30B-A3B-Instruct-4bit/tree/93b3cbddd65ed4babff8f22fba491cdba7a21778)

**E‑VOC.** `fetch.py` uses requests to retrieve 2,880 category and 720 GPT intensity waveforms plus three annotation tables. We verified every file against the pinned release. Save the emotion2vec+ large ONNX export as `emo.onnx` (SHA‑256 `fb3857310f20d298ee3f10dcebf01bdbb69d4e1722f8f0aa7cea20d31324417f`). The model supplies category probabilities and 1,024-dimensional pooled embeddings, using ONNX 1.23.2 and ONNX Runtime 1.32.0 with one or two CPU threads. Its native anger, happiness, sadness, surprise and neutral map to the corresponding options, with disgust and fear counted as Other and unknown as Unclear. [Original emotion2vec+ large](https://huggingface.co/emotion2vec/emotion2vec_plus_large) · [Pinned conversion](https://huggingface.co/Voldorn/emotion2vec-plus-large-onnx/tree/cdcbc0964e2fa3092f79937287d4222056bc12fc)

```sh
export PYTHONPATH=".:${shared}"
python fetch.py
python emotion.py
python speech_model.py "$gemma_model" gemma.jsonl
python speech_model.py "$qwen_model" qwen.jsonl
python prepare.py all
python prepare.py gpt
cd intensity
python ../emotion.py intensity
python ../speech_model.py "$gemma_model" gemma.jsonl intensity
python ../speech_model.py "$qwen_model" qwen.jsonl intensity
PYTHONPATH=.. python ../intensity_data.py
cd ..
```

**EmoNet.** Download the three original pinned parquet files `data/train-00000-of-00003.parquet` through `data/train-00002-of-00003.parquet` as `emonet/0.parquet` through `emonet/2.parquet`. We verified all three SHA‑256 values against LFS. Obtain `emonet_labels.parquet` and `emonet_pred_target.npy` from the pinned LAION benchmark directory and place them in `emonet/`. The former provides duration, class and per-expert grades. We check its ordering and selected grades against the original records. [Original files](https://huggingface.co/datasets/t1a5anu-anon/emonet-voice-bench/tree/c0067f7b2c1b303d77394b42c09836f7be84932c/data) · [LAION benchmark files](https://huggingface.co/laion/voiceclap-commercial-attribute-heads/tree/8441fbd4050fb670c34453d99b3fdae7e8513667/bench/emonet)

```sh
cd emonet
python prepare.py
python generalist.py "$gemma_model" gemma.jsonl
python generalist.py "$qwen_model" qwen.jsonl
cd ..
```

**VoiceCLAP.** Obtain `model.safetensors`, `config.json`, `modeling_voiceclap.py` and `configuration_voiceclap.py` from the LAION encoder release as `vc.safetensors`, `vcc.json`, `vcm.py` and `configuration_voiceclap.py`. Obtain `heads.pt` and `voiceclap_heads.py` from the attribute head release. Place all files at the scratch root. Our PyTorch 2.15.0, transformers 4.57.6 run used the MPS backend in float16, 4 waveforms per batch. Reported specialist correlation in EmoNet compares public scores with our recomputed outputs. For E‑VOC, the four selected heads are Anger, Elation, Sadness and Astonishment_Surprise. Additional dependencies are pandas, pyarrow, PyAV and safetensors. [Pinned encoder](https://huggingface.co/laion/voiceclap-commercial/tree/4e0170bf9a7e29704dd3a26ca92855b3cdd8706c) · [Pinned heads](https://huggingface.co/laion/voiceclap-commercial-attribute-heads/tree/8441fbd4050fb670c34453d99b3fdae7e8513667)

```sh
python voice.py
python prepare.py gpt
cd intensity
PYTHONPATH=.. python ../intensity_data.py
cd ../emonet
python assemble.py
cd ..
bash replay.sh
```

The initial prepare steps establish the clip order. After VoiceCLAP finishes, the final prepare steps attach the extra embeddings and scores. Rebuilding with different audio or inference libraries can produce slight numerical differences even when IDs and labels agree.
