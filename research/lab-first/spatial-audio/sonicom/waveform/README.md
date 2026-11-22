# Which side did the sound come from?

On all 360 distinct off-midline reconstructions, the earlier ear identifies the intended side. The participants’ recorded VR pointers were on the intended side in 1,052 of 1,080 trials (97.41%). A side check has little value as evidence of a human listener under these conditions. A finer response preserves a measurable difference between the two spatial filters chosen for each listener.

## Same trials, different questions

Imperial College London selected a predicted Best and Worst non-individual head-related transfer function (HRTF) for each listener. This analysis includes every horizontal Best/Worst record from the Daugintis2025 subset of SONICOM #58. There are 18 listeners × 2 conditions × 12 directions × 3 repetitions. For side, exclude only 0° and 180°. The remaining directions are at least 30° from the median plane. Each row in the table uses the same 1,080 trials. Intervals are 95% percentile intervals from 20,000 paired resamples of whole listeners, conditional on this filter set. [Study, §III](https://doi.org/10.1121/10.0043130) · [Pooled trial records](https://ecosystem.sonicom.eu/databases/58)

| Criterion on the human pointer | Best | Worst | Best minus Worst, percentage points |
|---|---:|---:|---:|
| Correct side | 529/540 (98.0%) | 523/540 (96.9%) | +1.1 [−0.6, +3.0] |
| Within 30° great-circle distance | 373/540 (69.1%) | 284/540 (52.6%) | +16.5 [+8.0, +25.7] |

These results measure the information lost when a continuous response is reduced to a binary answer. The 30° criterion is retrospective and illustrative. The playback system already knows the requested direction. The human pointer measures where a particular listener perceived it. The analysis estimates how well a criterion distinguishes the two conditions on average. Individual filter selection from one tap requires its own validation.

## What the digital stereo signal reveals

* **Side from timing** scored 360/360 unique listener–filter–direction combinations, corresponding to 1,080/1,080 repeated trials. We take the sign of the peak interaural correlation lag at 200–1,500 Hz within ±1 ms. The advantage over listener side accuracy is 2.59 points [0.83, 5.09]. Broadband channel power alone scores 359/360 (99.72%). Both rules use only stereo samples and zero training labels. One reconstruction per combination is shared across its three repetitions.
* **Timing sensitivity** covers three contiguous 100 ms pulses (300 ms source) and the initial assumption of two 100 ms gaps (500 ms source). Both yield identical side counts, including when the output is cropped to source duration. A second noise seed, omission of headphone EQ, and substitution of the public common-ear MAT EQ yield the same counts. Per-ear EQ from the MAT files gives 359/360 for each cue at either gap.
* **Angular precision** includes all 1,296 horizontal trials. With zero gaps, 778 human pointers (60.03%) were within 30°. A nearest-neighbor decoder using timing and level reached 618/1,296 (47.69%). Adding normalized log power in 24 bands per ear raised that to 1,095/1,296 (84.49%), or 1,080/1,296 (83.33%) with gaps. Snapping pointers to the closest of the 33 possible sources gives 452/1,296 exact for humans and 909/1,296 for the spectral decoder with zero gaps. The decoder uses a second synthetic noise realization over all 33 positions, excludes the test HRTF donor and test listener EQ from its dictionary, and standardizes features on the remaining dictionary. Labels are requested directions. This comparison favors a decoder with knowledge of the source grid, access to clean digital samples and a training set from the same simulator. Human pointing includes motor error. Predicting individual perceptual errors is a separate objective.

## Playback, provenance and burden

The #58 logs specify 20 measured donor filters and 18 listener-specific HD 650 equalizers. We retrieved every named 48 kHz `.3dti-hrtf` and `.wav` from the Imperial server. Every donor’s 793 directions × 2 ears agree exactly with the matching #3 SOFA at float32 precision, including sample delays. SOFA front is +x, left is +y (first receiver) and up is +z. Each trial direction is on the measurement grid. We assume the logged azimuth uses the same handedness. Mirroring both direction mappings preserves pooled side scores for each listener and condition because the complete grid is symmetric. We restore independent per-ear sample delays before convolution. The minimum-phase qualifier refers to the free-field compensation. All named EQ WAVs are mono. Seventeen match the #17 MAT common-ear filter after float32 conversion. P0250 differs, and we use its named WAV for the main analysis. [Imperial files and conventions](https://www.axdesign.co.uk/tools-and-devices/sonicom-hrtf-dataset) · [Acoustic SOFA](https://ecosystem.sonicom.eu/databases/3) · [Headphone filters](https://ecosystem.sonicom.eu/databases/17) · [3DTI format](https://github.com/3DTune-In/3dti_AudioToolkit/blob/master/3dti_ResourceManager/HRTF/HRTFCereal.h)

The original paper specifies three 100 ms Hann-windowed Gaussian bursts. The related Poole/Pirard protocol explicitly gives 300 ms total. We simulate three independently drawn bursts with a fixed seed shared across directions. Full convolution has an additional 50.625 ms of filter tail and padding. The exact source samples, historical asset versions, Unity settings, head offsets, and acoustic signal at the eardrums remain unverified. This is a static digital reconstruction. The closest matching source files are identified by name and independently checked coefficients. [Daugintis et al.](https://www.research.unipd.it/handle/11577/3592859) · [Pirard & Poole, §2.3.1](https://arxiv.org/html/2606.30114v1) · [3DTI rendering](https://pmc.ncbi.nlm.nih.gov/articles/PMC6411112/)

The original paper and #57 logs cover 17 listeners. All 1,224 horizontal Best/Worst rows for those listeners match #58 on timestamp, block, trial, HRTF and target/response angles. The additional #58 participant (P0001) supplied 60/60 correct side judgments. The original 17 supplied 992/1,020 (97.25%). Across all 18 the individual range is 48–60 correct out of 60. The first test block yielded 351/360 (97.5%) after familiarization. The paper reports a mean 11 min of loudspeaker familiarization and 31 min for 297 test trials. Participants centered their heads, heard a sound via equalized headphones and pointed in 3D with a VR controller. For 1,064 eligible off-midline records with a preceding trial in the block, median timestamp spacing was 4 s (IQR 4–5 s), including trial setup. First-time phone performance and tap latency remain unmeasured. [Original logs](https://ecosystem.sonicom.eu/databases/57) · [Protocol](https://doi.org/10.1121/10.0043130)

## Reproduce in scratch space

Run from this archive directory with Python 3.12 and curl. The manifest pins 94 public files (101 MB) by SHA-256. Local output includes a waveform and hash for every listener–condition–direction combination at each gap setting, plus per-item predictions and aggregate results. Source rights are described at the linked databases.

```sh
scratch=$(mktemp -d)
cp fetch.py render.py measure.py score.py sources.json "$scratch"/
cp results.json "$scratch"/expected.json
cd "$scratch"
python3.12 -m venv .venv
.venv/bin/pip install numpy==2.5.4 scipy==1.18.1 h5py==3.16.0
export PYTHONPATH=.
.venv/bin/python fetch.py
.venv/bin/python measure.py
.venv/bin/python score.py
cmp results.json expected.json
```

The scripts check input hashes, channel order, coefficients and delays, WAV readback and hashes, source-log alignment, repetition counts, side conventions, and the reported human great-circle errors. The comparison of result files is byte-exact on the tested platform. Floating-point summaries can vary slightly across platforms.
