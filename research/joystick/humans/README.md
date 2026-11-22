# Can a first-time viewer identify a camera command?

**The clearest first-trial evidence is for left versus right travel.** After 0.6 seconds of simulated translation, 29 of 35 people reported an angle on the correct side of straight ahead on their first recorded demo trial (82.9%, 95% Wilson interval 67.3–91.9%). The estimate comes from an ultra-wide dot display. The joystick proposal asks a first-time viewer to name an action in an authentic generated clip, where turning right and traveling sideways right are competing answers. Accuracy, uncertainty and response time for that task remain open. In two replays, adding three human judgments per candidate gave little incremental value for selecting a legible rendering once a predictor had learned from other viewers and motion settings. [Short-motion data](https://doi.org/10.60834/tam-datahub-20) · [Heading and yaw study](https://www.cns.nyu.edu/heegerlab/content/publications/Burlingham-PNAS2020.pdf) · [Steering study](https://doi.org/10.7554/eLife.110770.1)

## What people actually reported

| Study | Exposure and response | Measured success | Scope |
|---|---|---|---|
| [Reisenegger et al., Exp. 1A](https://doi.org/10.60834/tam-datahub-20) | A dot field translated for 0.6 s. Viewers adjusted an angle afterward. | Correct sign on 29/35 first `demo1` trials with nonzero heading, 195/213 (91.5%) across the six demo trials and 4,929/5,120 (96.3%) in the subsequent `exp1` phase. | Forty people. The other five first trials had a straight-ahead target. Nonzero headings ranged from ±10° to ±55°. The demo starts with egocentric reporting. The timing includes 0.5 s of static dots on each side of the motion and a further 0.5 s before reporting. Full interaction time exceeds 2 s. |
| [Burlingham & Heeger](https://archive.nyu.edu/jspui/handle/2451/61543) | Repeated 4 s trials with feedback. Choose left/right heading while yaw varies. | On 35 settings with opposing yaw and heading signs, accuracy rose from 64.9% with the first flow field held constant to 82.9% with evolving flow. Aligned settings gave 88.2% and 87.9%. | Five shared observers, 87 matched nonzero heading × yaw settings, 11,305 responses. This measures how rotation biases perceived travel. Observers reported heading alone. |
| [Zorpala & López-Moliner](https://osf.io/b37rg/) | Continuously steer a wheel to indicate perceived direction during simulated walking. The path starts almost straight and gradually bends. | Correct turn sign in 1,513/3,600 trials at 2 s (42.0%), 1,969/3,600 at 3 s (54.7%), 3,150/3,600 at 5 s (87.5%) and 3,586/3,600 at 8 s (99.6%). | Twelve viewers, two curved paths, five fixation positions and three texture treatments in one scene. At 2 s, 21.2% of reports are centered, counted as misses. Time reflects both emerging curvature and motor latency. |
| [ACaM, Table 6](https://arxiv.org/html/2607.03043v1) | Four-way camera-movement recognition on curated synthetic clips. Three graduate annotators trained in cinematography terminology. | Published human accuracy 98.05% overall, 97.72% on rotation, 98.04% on translation. Gemini 3.1 Pro scored 73.01%, 62.00% and 74.07%, respectively. | Ambiguous examples were reviewed and clips regenerated or refined. The public benchmark provides the final key. Trained scores describe the curated task. [Project comparison](../acam/) |

The first `demo1` row is the earliest report identifiable in that file. Prior familiarity outside the recorded session is unknown. Later phases repeat viewers and differ in trial mix, so the change in accuracy has several possible causes. The dot-field and steering scores reduce continuous reports to their sign. No historical study here measured an “unclear” button on a two-second generated clip. The [WorldReward ranking study](../ranking/) measures preference after seeing the requested motion. The [expert-label transfer study](../external/) measures a separate benefit from learning across examples.

## Do three judgments improve selection?

Both replays compare two rendering treatments for the same motion. The outcome is the held-out observer’s recognition rate on the selected treatment, averaged equally over comparisons and observers. The baseline already has human data on other settings. To add three votes per candidate, independently draw three distinct other viewers for each candidate and one response per viewer at that setting. Update the prior as `(10 × prior + correct votes) / 13`, then choose the higher estimate, splitting ties evenly. The script averages exactly over the vote-count distributions. Ten is an exploratory prior weight. Intervals resample viewers and blocks of settings independently 5,000 times, conditional on the fitted priors. Observers see different realizations of the same settings.

| Candidate choice | Prior | Prior + 3 votes per candidate | Difference in percentage points, 95% interval |
|---|---:|---:|---:|
| NYU, constant versus evolving flow, 4 s | 85.36% | 84.95% | −0.41 [−1.11, +0.22] |
| Steering, paired textures, 3 s | 62.89% | 62.25% | −0.64 [−1.49, +0.29] |
| Steering, paired textures, 5 s | 92.89% | 92.83% | −0.06 [−0.29, +0.36] |

The NYU prior is logistic regression with a slope on absolute heading and an intercept per mode × relative yaw (L2 penalty 1). It holds out the viewer and the heading magnitude, then compares the modes at identical heading and yaw. Always selecting evolving flow yields 85.34%. The steering prior is a ridge fit (penalty 2) on motion metadata and dense optical flow, leaving out the viewer and fixation position. It ranks three texture pairs per direction × fixation. Bootstrap blocks are heading magnitude for NYU and fixation position for steering. These results concern a specific update rule and small, controlled stimulus families.

**Model comparison.** On the 30 curved steering conditions, a dense-flow readout trained on the known turn sign classified 30/30 at both 3 s and 5 s when holding out each fixation position. The other fixation positions retain the same two paths. A single Codex read in the research chat, using seven evenly spaced 180 × 102 frames per clip, scored 23/30 and 16/30. The reader knew the task and aggregate human results, with item assignments hidden until both sets of guesses were recorded. Of 22 conditions screened as ≥80% correct at 5 s by six viewers, the other six averaged 95.3%, Codex scored 13/22, and the flow readout scored 22/22. At 3 s only one condition met that screen. The archived videos represent the VR conditions, with individual textures and gaze varying during the original trials. Different displays and sparse frames limit the human–Codex comparison. The flow result makes this a weak candidate for establishing a robust human advantage.

## Where the offline evidence ends

The missing measurement is a first-time viewer’s response to the actual generated output. A future study could mix unfiltered generations with accurate reference clips from the same scenes. Hide the command, distinguish turn from sideways travel and allow “unclear or mixed.” Record time to answer, uncertainty and the full confusion matrix. For the lab’s decision, use three votes to choose between two outputs with the same scene and command, then score recognition by fresh viewers against a calibrated pose-and-flow selector. This measures whether buying the votes changes which clip the lab should keep.

## Reproduce

[results.json](results.json) contains aggregate measurements. [sheet_read.csv](sheet_read.csv) preserves the 60 research-chat guesses in their presentation order. [analyze.py](analyze.py) reads four separately obtained, hash-verified archives. The script uses temporary files for video decoding. All participant-level records and third-party media stay in the external inputs. Obtain the files under the local names below, then run from this directory with Python 3.12, NumPy 2.3.5, SciPy 1.18.1 and opencv-python-headless 5.0.0.93.

- `Behavioural.tar` from the [Marburg archive](https://tam-datahub.online.uni-marburg.de/bitstreams/631885a6-ae7a-4cad-ab03-c5835efd28b0/download). The timing is from `01_demo_selfmotion.py`.
- `nyu.zip` from the [NYU archive](https://archive.nyu.edu/bitstream/2451/61543/6/Burlingham%20Heeger%20PNAS%202020%20Data.zip). The scorer uses the authors’ paired, recoded Stan arrays for `pm_first` and `tvpm`.
- `raw.zip` and `videos_exp.zip` from the [steering reports](https://osf.io/download/5c38y/) and [reference movies](https://osf.io/download/69610d74fc630d6b6d8448a3/). The scorer resets the encoder to the tenth sample, unwraps the angle and takes the nearest timestamp. It recomputes Farnebäck flow at 10 Hz on the textured lower part of `run_with_dot` movies.

```sh
python3 analyze.py /path/to/inputs > /tmp/heading-results.json
diff -u results.json /tmp/heading-results.json
```

