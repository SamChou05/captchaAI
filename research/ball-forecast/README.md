# Can one tap reveal intuitive physics?

The ball fades while falling toward a goal among ramps. A person predicts whether it will hit the goal. The physics engine supplies the eventual outcome. Human responses supply the probability that someone sees the outcome coming, and how quickly. That distinction could help evaluate a video model on events people find predictable.

## Decision

Set aside this version as a verification task. The primary Codex observer got 47 of 48 scenes correct, including 42 of the 43 in which the ball disappeared before the outcome. The other two observers got 46 and 47 correct. Historical participants averaged 86.3% accuracy with a median response time of 1.09 seconds from clip onset. The only scene missed by all three observers was [T038](https://github.com/flxsosa/physics_abstraction/blob/21152f20d746ad2157cd25d414d65aa93db83c14/experiments/experiment1/img/stimuli/trial/high_nocol_nosp_4.mp4). There, 38 of 47 people were correct and 24 of 47 were correct within two seconds.

| Path | Simulation length | Scenes | People correct | People correct within 2 s | Primary Codex correct |
| --- | --- | ---: | ---: | ---: | ---: |
| Straight | Short | 8 | 91.8% | 89.9% | 8/8 |
| Straight | Medium | 8 | 95.7% | 93.6% | 8/8 |
| Straight | Long | 8 | 94.4% | 90.7% | 8/8 |
| Indirect | Short | 8 | 82.7% | 81.1% | 8/8 |
| Indirect | Medium | 8 | 81.6% | 70.5% | 8/8 |
| Indirect | Long | 8 | 71.8% | 58.2% | 7/8 |

Increasing the prediction horizon on indirect paths reduced human accuracy and speed. Selecting likely human-friendly scenes with five pilot judgments retained about 36 of 48 scenes on average. Held-out people were 91.3% correct and the primary model was 99.5% correct on those selections across 100 splits.

Five fresh judgments per scene made a small, variable contribution to predicting human accuracy. With a baseline using the experimental conditions, model reads and simulated physics, average forecast error decreased from 14.91 to 14.46 percentage points RMSE. The central 90% of gains across participant splits ranged from −0.59 to +2.57 points. A simpler condition-only baseline did better on this small data set, improving from 13.50 to 12.00 points after adding pilot judgments, with gains ranging from −0.22 to +3.17 points. These ranges describe the sensitivity to participant assignment. For predicting accuracy within two seconds, the model-and-physics baseline improved from 13.19 to 12.77 points. The comparison is about predicting other people on a calibrated scene. A training benefit on new scenes remains an open question.

## Protocol before scoring

Use all 48 scenes from experiment 1 of Sosa, Gershman and Ullman. The study crosses three simulation lengths, two path types and two outcomes, with four scenes in each cell. The public responses cover 47 participants, each seeing all 48 scenes in random order. Include all 2,256 responses, counting the nine timeouts as incorrect. Measure time from clip onset. The implementation includes six practice clips and a five-second response window. Participants can answer during playback. [Paper](https://gershmanlab.com/pubs/Sosa25.pdf) · [Pinned materials](https://github.com/flxsosa/physics_abstraction/tree/21152f20d746ad2157cd25d414d65aa93db83c14)

Three fresh contexts using the session’s default Codex configuration judge each scene with source names and keys hidden. Two see three frames sampled at 0, 0.4 and 0.8 seconds, with no practice or feedback, in opposite orders. Two short clips have missing frames shown as black in these cards. The third observer sees eight frames evenly spaced over each entire released clip, one trial at a time, after six practice examples with answers. It also receives an explicit explanation that the ball stops at the floor. This richer condition is the primary comparison. All three make a binary prediction and estimate how many people would predict a hit. These are three contexts of one model with unrestricted time. The people saw videos, and the models saw stills. An exact model checkpoint identifier is unavailable.

**Difficulty.** Compare accuracy and human response time by simulation length and path type. Inspect items missed across contexts. In 100 random participant splits, use five people to identify items with at least four correct responses within two seconds. Estimate accuracy and speed using disjoint participants, and compare Codex on those same items. Two seconds is an exploratory threshold motivated by the roughly one-second stimulus. These are practiced participants.

**Data value.** For each scene, forecast the fraction of a separate group who will answer correctly. Compare a calibrated baseline using known outcome, path type, simulation length, Codex’s answer, and its forecast of human responses against the same inputs plus five pilot taps on that scene. Include an additional noisy-physics feature if independent simulator outputs can be reproduced. Split participants into five pilots, 21 for fitting and 21 for testing. Hold out one of four scenes in every design cell (fold by filename suffix). Fit a ridge regression with standardized inputs and penalty 1 on the other 36 scenes. Compare predictions with observed rates on held-out scenes using root mean squared error in percentage points. Repeat with the target defined as correct within two seconds. Repeat 100 participant splits, seed 2026. Report sensitivity across these splits. This test asks whether fresh taps improve predictions on the sampled scenes. Transfer to unseen scenes without collecting new taps requires a separate experiment.

## Stimulus audit and reproduction

The paper describes four practice examples. The released experiment and behavioral logs specify six. The first three show complete paths. The following three use fading balls. Five main clips contain the endpoint, with frame counts of 115, 49, 22, 48 and 56. All other clips have 65 frames. The 43-scene check was specified after inspecting durations and before scoring the primary observer. The cells in the table use the authors’ path and simulation-length labels. The authors selected many scenes to be robust to small changes of initial position, so this sample favors predictable outcomes. [Task implementation](https://github.com/flxsosa/physics_abstraction/tree/21152f20d746ad2157cd25d414d65aa93db83c14/experiments/experiment1) · [Historical generator](https://github.com/flxsosa/physics_abstraction/tree/9908c86d4f4c678d5a8aa15826456af9bf19f7fc)

Run `python3 analyze.py` with NumPy installed. It downloads the pinned public human CSV, checks all 2,256 responses, then scores the 144 blinded judgments stored in `observations.csv`. The CSV maps the neutral trial IDs to original clip names. Each observer supplied an answer and an estimate of the fraction of people who would predict a hit. The regression uses the mean of all three model forecasts and their mean correctness. A condition-only comparison was added after inspecting the primary results. The code outputs scene totals and split sensitivity for all three baselines. A new model run may produce different answers.

To recreate the cards, take the source MP4s in `experiments/experiment1/img/stimuli/trial/` and rename them using the CSV mapping. The six practice clips are `comprehension/comp_0.mp4` through `comp_5.mp4`. The first two observers saw 200 × 250 pixel panels at frames 0, 24 and 48, tiled horizontally. The primary observer saw eight panels at zero-based indices `round(i * (frame_count - 1) / 7)` for `i` from 0 to 7, tiled four per row in two rows with two-pixel white gutters. The practice answers in order were no, yes, yes, yes, no, no. Each observer saw the same randomized ID mapping. Observer B went in descending order and the other observers went in ascending order.

The historical simulator reproduces all 48 outcomes, including the terminal frame counts of the five atypical clips. The most recent repository version has different geometry. To regenerate the four physics features, use a checkout at `9908c86d4f4c678d5a8aa15826456af9bf19f7fc` and run the command below from this directory. It verifies the exact outcome, duration, ramp contact, and hit frequencies under two perturbations to the initial position. Each frequency uses 128 Gaussian draws generated by a scrambled Sobol sequence. No participant judgments enter the simulation.

```sh
uv run --isolated --python 3.12 --with numpy==2.3.5 --with scipy==1.18.1 --with pygame==2.6.1 --with pymunk==6.11.1 simulate.py /path/to/physics_abstraction
```
