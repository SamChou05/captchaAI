# Where did the sound come from?

**Drop the direction check for verification. Keep pointing as a way to calibrate a spatial-audio evaluator.** With real headphone listeners, the easiest check was which side a sound came from. People passed **797/808** times and the difference in arrival time between the two channels passed **808/808**. Requiring a direction within 45° dropped human success to **405/1,004**. A stereo matcher using filters measured on other heads reached **880/1,004**. Using the public bank that includes the actual filters, it recovered **every exact target**. [Verification results](verification.json)

The angle within the correct side does tell a lab something. Training on about **126 passing responses from 128 attempts** improved prediction of a new listener's angular error on a held-out rendering condition. Forecast error fell from **25.30° to 22.29°**, a **3.01° reduction [0.74°, 5.06°]** against the published Bayesian Listener model. On these exact 433 test cases people passed the side check 427 times and the interaural delay passed all 433. At a given intended location the human-trained selector produced **54.24°** mean listener error versus **52.89°** for the published model. The strongest evidence concerns learning which *directions* are hard to hear. Handing the system a choice of filters for the same direction tests a different ability. [Forecasts](calibrated.json), [filter selection](results.json)

## What the lab actually learned

Tsai and Cheng’s UIST 2026 Hear-to-Hear system asks a person to compare two spatializations, then adaptively selects a head-related transfer function (HRTF) for that person. A separate test asks them to point to the perceived origin of speech. Sixteen novices completed eight conditions with passive wired Sony WH-1000XM6 headphones in a quiet room. For the combined ear-measurement and preference method with head tracking, the authors report a **3.48° reduction** in great-circle error relative to generic with tracking, posterior interval **0.15° to 7.02°**. Preference learning alone with tracking yielded **3.32° [−0.07°, 6.83°]**. The published improvement is personal to the listener and uses **20 pairwise comparisons**. In the raw logs the median pairwise time is **16.33 s** for static preference and **17.70–21.07 s** in the tracked conditions. The pointing responses in that study evaluate the selected rendering. Independently, Barumerli and colleagues explicitly fit an auditory model’s listener-specific noise parameters to human pointing responses. This supplies a concrete training use for the perceived angle itself. [Hear-to-Hear, sections 4–5](https://www.lungpancheng.tw/publications/hear-to-hear-uncertainty-aware-head-tracked-interaction-for-personalized-spatial-audio/hear-to-hear.pdf), [pairwise timings](pairwise.json), [Bayesian Listener documentation](https://bayesian-listener.readthedocs.io/en/latest/index.html), [2026 model validation](https://arxiv.org/abs/2606.24367)

For our replay we chose the two static conditions with public filters and a common target grid. Each of the 16 listeners judged all 45 directions using the generic filter (`g`) and their preference-selected filter (`u`). We screened the source transcripts for ordinary speech before measuring performance and kept a matched pair only if both prompts qualified. This gave **502 listener–direction pairs, 1,004 trials, ten public HRTFs**. The participant and nominal target match within a pair. The study randomized the underlying sentence separately for each condition. Our rendering selector sees the filters and target. Its effect averages over this randomized speech. It would take a paired listening test with the same dry sentence to measure a within-utterance rendering effect. [Original records](https://github.com/yuchen-tsai/Hear-to-Hear/tree/65785fffe1b543f45421ff0a36603f81ca70392d/logs), [prespecified comparisons](PLAN.md), [sentence subset](common.py)

## Human and machine direction judgments

| Rule | Human passes | Best matcher using 24 other heads | Matcher including source filters |
|---|---:|---:|---:|
| Left/right | 797/808 (98.6%) | 808/808 (100%) | 808/808 |
| Front/back | 381/700 (54.4%) | 648/700 (92.6%) | 700/700 |
| Above/below | 427/792 (53.9%) | 675/792 (85.2%) | 792/792 |
| Within 45° on the sphere | 405/1,004 (40.3%) | 880/1,004 (87.6%) | 1,004/1,004 |

Binary axes exclude sources within 15° of the dividing plane. Side classification by either the delay or total energy difference alone is perfect. For the other-head matchers the table shows the better of nearest and five-neighbor estimates per rule, both reported in the raw results. Among the **124** cases missed by the five-neighbor model under the 45° rule, **25** people met that criterion and the known-bank model recovered **124**. The subset that defeats the strongest measured automatic method is empty. The waveform classifier receives only two audio channels. It compares frequency-dependent differences in phase and level to those of public render filters. It has access to the known 45 candidate positions, as a solver could after observing the task. Its estimates use the completed waveform. [All models, counts and intervals](verification.json)

The median speech clip lasted **2.33 s**. The original pointing UI allowed up to three plays, a direction selection and submission. From consecutive submission timestamps the median interval was **10.48 s**. For the side subset, **62/789** passed within five seconds and **367/789** within ten using this proxy. The first trial in each eligible condition yielded **19/19** correct sides and **6/22** within 45°. Those are first trials within sessions in a 150-minute counterbalanced experiment with warm-up. First unpracticed taps, time from audio readiness, skips, uncertainty and performance on other playback hardware remain open. A phone’s speakers change the left/right cues presented by headphones. [Task implementation](https://github.com/yuchen-tsai/Hear-to-Hear/blob/65785fffe1b543f45421ff0a36603f81ca70392d/experiment_app.py), [timing results](verification.json)

## Does a population of taps improve rendering?

For each held-out listener and target azimuth, exclude that listener, azimuth, dry speaker IDs and sentence IDs from training. Select 128 individual trials and compare a ridge estimator trained on their angular errors with the same estimator trained on synthetic errors. Each label budget is per fitted model. A second arm draws 128 trials eligible for left/right checking and uses only passing responses. Match its synthetic training examples and condition the simulated response distribution on passing. The specialized teacher is **Bayesian Listener 0.3.0**, using the true rendering HRTF and 24 different HUTUBS reference heads as a population proxy. Each simulated listener contributes 24 samples with sensory and pointing noise. The HRTF-dependent scores use the filter, and the waveform checks above use actual reconstructed speech. The source participants’ private ear filters are outside this release. [Specialist implementation](specialist.py), [published model](https://bayesian-listener.readthedocs.io/en/latest/background.html)

| Selector | Mean listener error on 502 pairs ↓ | Error on 404 side-eligible pairs ↓ |
|---|---:|---:|
| Always generic | 60.69° | 53.48° |
| Always preference-selected | 59.97° | 54.07° |
| Direct Bayesian Listener | 59.34° | 52.89° |
| Matched synthetic judgments | 59.41° | 52.96° |
| Human judgments | 61.06° | 54.24° |

The side column uses **126.27 passing labels per 128 attempts** on average and the matched synthetic condition uses that exact mask. Human minus direct specialist is **+1.72° [−0.57°, +4.24°]** overall and **+1.35° [−0.95°, +3.58°]** on side cases. The personal candidate already costs 20 comparisons in the original study. These are additional population labels for choosing between the two existing filters. Requiring a full 45° pass left **51.61 labels per 128 attempts** and yielded **60.91°** versus **59.81°** for matched conditional synthetic labels. [Full results](results.json)

We also replayed a small change in playback angle on the fixed generic filter. Given an intended location, a model can command that location or a neighboring sampled azimuth or elevation. We scored the recorded pointing response for the chosen command against the intended location, across **591 decisions**. Error was **60.48°** with the original command, **60.06°** after training on 128 other people's responses and **59.53°** under the specialist. Replacing eight of 128 judgments with the same listener’s responses on other content yielded **59.45°**, change **−0.07° [−3.45°, +3.06°]** against the specialist. The estimate relative to a matched adjustment trained on eight other people's labels was **−0.94° [−2.09°, −0.01°]**. This is an exploratory replay that reuses responses across neighboring decisions. [Design](STEERING.md), [results and listener-cluster intervals](steering.json)

## Which mistakes can the evaluator predict?

After the primary analysis we reserved a third condition as a fresh outcome. In the static combined ear-measurement and preference condition (`eu`), **15** listeners selected public filters and contributed **542** eligible trials. We excluded the one person whose winner was a private filter. The new outcomes come from the same study cohort. Each particular fit excludes its test listener, filter, azimuth, dry voices and sentence IDs entirely. A six-feature ridge model uses four coordinates describing the direction and the specialist’s two forecasts. It learns to predict the angular error and the probability of a response within 45°. The side model uses only accepted training labels from eligible directions and evaluates on all **433** side-eligible trials. Each trial is scored against a real person’s response. [Fresh-condition protocol](CALIBRATION.md), [results](calibrated.json)

| Evaluator | Forecast MAE, all 542 ↓ | MAE, side 433 ↓ | Brier, side ↓ |
|---|---:|---:|---:|
| Mean human error | 29.64° | 24.94° | 0.2522 |
| Median human error | 29.55° | 25.13° | 0.2522 |
| Direct Bayesian Listener | 28.93° | 25.30° | 0.2888 |
| Specialist + human mean offset | 28.57° | 25.10° | 0.2600 |
| Specialist + human slope/intercept | 28.79° | 24.58° | 0.2521 |
| Physical cone of confusion, zero labels | 27.26° | 24.47° | 0.2298 |
| Human-trained, direction features only | 25.39° | 22.24° | 0.2258 |
| Human-trained, all six features | 25.39° | 22.29° | 0.2267 |

The median control uses the empirical success frequency for its binary forecast. Against global affine calibration the six-feature model reduces MAE by **3.40° [1.43°, 5.62°]** overall and **2.28° [0.55°, 3.88°]** using side-passing judgments. The cone model assumes correct lateral angle and random position around the corresponding cone. Against it the MAE reduction is **1.87° [−0.01°, 4.28°]** overall and **2.18° [−0.25°, 5.70°]** on side cases. The side Brier reduction versus the cone is **0.0030 [−0.0202, +0.0261]**. Four known direction features with human supervision match the full model.

**Finding items to review.** A single 128-label fit ranks a queue of 8–15 trials from one held-out listener and three withheld azimuths. Among the highest-risk quarter, the fraction of actual 45° failures is **79.96%** with human training, **70.74%** with the specialist, **71.15%** with the cone and **78.95%** with a zero-label heuristic that favors locations high above or below ear level and near the midline. The gain against that last heuristic is **1.01 pp [−1.09, +3.12]**. Using side-passing labels the yields are **74.73%, 63.15%, 66.11%, 73.33%**, respectively, gain **1.40 pp [−2.09, +5.35]** against the heuristic. At a *fixed* target direction across listeners and rendered filters, the full model’s failure AUROC is **0.528**, the specialist’s **0.526** and a geometry-only rule’s **0.500**. These controls were added after the first forecasts. The heuristic uses the sum of absolute height and proximity to the midline. The geometry explains much of the observed review yield. [Queues and controls](calibrate.py)

**Choosing a placement.** If a designer can choose the elevation of a sound at a given azimuth, picking the predicted easiest position gives **53.59°** actual error on 134 groups versus **69.39°** for the specialist. Simply picking the height closest to ear level gives **55.07°** and using the cone gives **53.08°**. On side-eligible groups the human-trained and ear-level policies give **46.41°** and **46.62°**. This measures location choice when the designer can change the target. The earlier filter comparison holds the target fixed.

## Reproduction and limits

We reconstructed each static trial from its logged McGill speech file and the exact HUTUBS filter. The source application normalizes the dry signal, applies a 20 ms fade, chooses the nearest directional response and convolves the two channels with a common gain. A source audit found that its device negotiation tries **48 kHz** first. Our primary replay uses that rate with the original impulse samples and floating-point output. The logs omit the negotiated hardware rate. We repeated the study at **44.1 kHz**, the native HRTF rate. Room acoustics, device processing and each user's ears contribute additional variability. We chose neutral speech because the raw records link each judgment to the exact utterance and filter. Generalization to music, ambient sounds and different devices requires corresponding listening data. [Original renderer](https://github.com/yuchen-tsai/Hear-to-Hear/blob/65785fffe1b543f45421ff0a36603f81ca70392d/experiment_app.py), [speech archive](https://www.mmsp.ece.mcgill.ca/Documents/Data/), [HUTUBS filters](https://sofacoustics.org/data/database/hutubs/), [source hashes](source_hashes.json)

Main confidence intervals use 4,000 paired resamples of listeners and nominal locations, conditional on the archived training set. Fresh-condition forecasts resample listeners and target azimuths. Review uses one fitted model per queue and clusters by listener or fixed target according to the ranking question. We average 20 label draws for each fitted policy. Fits share archived training data across folds. Each label budget is the number used in one fit. The unit of evaluation is an archived pointing response. The secondary questions and extra controls are exploratory.

From this directory in a scratch copy, Python 3.12 with NumPy, SciPy, h5py and requests suffices to rerun the four analyses from compact arrays. The files contain anonymous listener indices, source identifiers, measured responses, reconstructed stereo cue predictions and specialist summaries.

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=2
python verify.py
python learn.py
python steer.py
python calibrate.py
```

For a complete rebuild, also install `bayesian-listener==0.3.0`. The script retrieves the pinned GitHub trial CSVs, the 242 MiB TSP archive and 39 HUTUBS files. The reference bank includes 23 people and one dummy head. The prepared arrays use 48 kHz. Set `RENDER_RATE=44100` before rebuilding for the rate sensitivity. Then run the four analysis commands above.

```sh
python fetch.py
python render.py
python specialist.py
python prepare.py
python -c 'import calibrate, steer; calibrate.inputs(); steer.inputs()'
```

At 44.1 kHz the delay check again recovers every side, the strongest matcher with other filters gets 854/1,004 within 45°, and the complete bank gets 1,004/1,004. The human-trained and Bayesian filter selectors yield 61.08° and 59.43°. The side-gated human and Bayesian evaluation forecasts give 22.23° and 25.07° MAE on the fresh condition.

A clean rebuild from the pinned raw logs and hash-verified audio and filter files reproduced all five result JSONs byte for byte. The 1,546 reconstructed angular errors agreed with the authors’ combined trial file within 5 × 10⁻¹³ degrees. Every target-to-filter mapping matched the original renderer. One waveform per public test filter, 15 in total, reproduced the original overlap-add implementation with maximum relative error 3.7 × 10⁻⁷. These tests validate the digital signal at the chosen rate. All 1,546 target directions were recovered exactly by the dictionary containing the source filters. [Authors’ combined results](https://github.com/yuchen-tsai/Hear-to-Hear/blob/65785fffe1b543f45421ff0a36603f81ca70392d/logs/localization_trials.csv)
