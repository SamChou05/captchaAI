# Are winding paths easy for people and difficult for a vision model?

**Set aside these particular endpoint tasks for verification.** Seven pilot participants identified 32 mazes where a separate group’s final gaze landed nearest the correct exit edge **98.59%** of the time. The median recorded gaze trace lasted **2.25 s**. An untimed Codex reader identified the correct exit edge on **32/32** of those mazes and **16/16** controls. Its task was to name the edge. The human task required fixating the exact exit and pressing a key. The comparison uses a coarse measure derived from the human recordings. [MIT study](https://proceedings.mlr.press/v210/li23a/li23a.pdf) · [Original stimuli and traces](https://github.com/jazlab/Maze_Task_2022/tree/f1073987df4174a44628f8063b19d74c28084f36)

## Human performance by number of turns

The 20×20 mazes contain a marked entrance and an unbranched passage leading to an edge. Participants saw a fixation cross at the entrance, viewed the maze until their response and then received visual feedback. They had practice trials, a chin rest and a calibrated eye tracker. The study tested 14 people, with each of 200 mazes scheduled twice. The public release includes 4,652 recordings. We exclude three where the recorded true path differs from the stimulus file and two shorter than 100 ms, leaving 4,647. Missing records could affect estimates. Trial files identify the stimulus and lack presentation order, so first-encounter performance remains unknown.

| Turns along the true route | Mazes | Median trace | Correct edge | Correct edge with trace ≤3 s |
| --- | ---: | ---: | ---: | ---: |
| 1–3 | 27 | 1.95 s | 89.88% | 76.25% |
| 4–5 | 66 | 2.20 s | 92.19% | 73.98% |
| 6–7 | 70 | 2.60 s | 86.47% | 60.14% |
| 8–12 | 37 | 3.05 s | 80.41% | 40.14% |
| All | 200 | 2.45 s | 87.70% | 63.18% |

We assign the last gaze sample to the nearest edge of the grid. Accuracy averages repetitions within person, people within maze, then mazes equally. Median durations pool recordings. Duration is the number of gaze samples at 1 kHz. The release lacks explicit stimulus-onset and keypress timestamps, so this is a proxy for time. Sampling gaze 100 ms earlier gives 87.60% edge accuracy. Median error between final gaze and the actual exit is 1.42 grid cells. Exits within two cells of a corner yield 63.35% edge accuracy versus 97.17% farther away, despite similar median location errors (1.45 and 1.40 cells). The coarse edge measure is especially sensitive to gaze error near corners. Turns also covary with path length.

## What the human responses add

The generator already knows the endpoint. The useful human label is whether someone finds it, and how quickly. Would collecting one or three judgments on **a specific maze** improve the selection of easy items beyond its known geometry?

We fit a ridge predictor using route length, turns, distance from exit to nearest corner and its reciprocal, shortest and longest straight runs, Manhattan distance from entrance to exit, and whether both are on the same edge. For each of 100 participant splits, fit on seven people and evaluate on the other seven. Give each maze an out-of-fold prediction from the other four of five maze folds. The augmented predictor adds the success rate of one or three pilot participants on the candidate maze, taking one recording per person. For training this update, expected pilot and target responses come from different people. Score each method by the held-out success rate on its top eight mazes per exit edge. We integrate pilot counts exactly for the regression and Brier score and average selection results across 50 draws per split.

| Selection target | Geometry predictor | Plus one pilot | Plus three pilots |
| --- | ---: | ---: | ---: |
| Correct edge | 98.96% | 98.96% | 98.98% |
| Correct edge and trace ≤3 s | 82.94% | 82.58% | 82.16% |
| End within three cells of true exit and trace ≤3 s | 76.86% | 76.78% | 76.54% |

For correct edge within three seconds the three-pilot change averaged **−0.78 points**, with a central 90% range across participant partitions of −2.98 to +0.36. These overlapping partitions describe sensitivity to the split. The Brier score, where lower is better, changed from 0.2152 to 0.2166. With these features, sparse judgments per target offer little extra information for selecting easy mazes. The geometry predictor itself learned from human outcomes on other mazes.

## Blinded model reads

Seed 20261325 divides 14 people into seven pilot and seven evaluation participants. Require at least four pilot participants per maze. Rank mazes within exit edge by the pilot’s rate of correct edge with a trace ≤3 s, then by edge accuracy, shorter mean trace and ID. Take the top eight per edge and four random remaining controls per edge. Randomize the 48-image packet, using the walls and entrance from the source. The model sees four diagrams per sheet and answers L, R, T or B. Among the pilot-selected mazes, 78.87% of held-out human responses had the correct edge and trace ≤3 s, compared with 60.94% of controls. The controls had 93.60% edge accuracy and a 2.76 s median trace. The model got all 48. The publicly available stimuli, untimed inspection and different reporting interface limit comparison to this packet. [Recorded choices](choices.csv)

Three additional historical studies report human performance by condition. Their published figures support a small visual audit. The figure subsets have limited coverage and no linked individual responses.

- **Crossings.** Houtkamp et al. reported 96.7% at 580 ms for zero crossings, 94.9–95.0% at 649–677 ms for one crossing, and 80.4% at 856 ms for two crossings. Participants practiced with 240 baseline trials, then completed 864 dual-task trials on eight stimuli while maintaining fixation. Three of 18 participants were excluded for poor performance. Codex got **8/8** on the entire endpoint set in Fig. 1A. The start branches differ across columns. Reading the starts and tracing the crossings gives `LRLR` on the first row and `RLRL` on the second. [Houtkamp et al. 2003](https://link.springer.com/content/pdf/10.3758/BF03194840.pdf)
- **Length and gaps.** With a 2.5 s display, increasing distance along the curve between two marks while keeping their spatial separation fixed reduced same-curve accuracy from 96.9% to 89.1%. A separate gap task yielded responses around 0.93–1.21 s and error rates of 1.0–6.3% across reported conditions. Codex got **8/8** connectedness judgments on one repeated layout (Fig. 3) and **8/8** gap judgments (Fig. 5, seven gap examples and one intact connection). [Jolicoeur et al. 1986, Tables 1–2](https://link.springer.com/content/pdf/10.3758/BF03198373.pdf)
- **Small mazes.** Semizer et al. had 24 people judge whether two markers were connected in 5×5 mazes, with free viewing until keypress. Correct-response geometric mean times ranged from 0.82 to 1.00 s and accuracy was 98–99% across three path widths. A second study reported 1.02 s and 98% for straight walls, and 1.12 s and 97% for wavy walls. Codex got **14/14** on figures 5 and 8. The authors offer trial-level data by request. [Semizer et al. 2025](https://link.springer.com/content/pdf/10.3758/s13414-024-03000-7.pdf)

The reader saw randomized figure crops without answer keys. In [saved figure choices](classic_choices.csv), panel numbers are one-based in reading order, restarting for each figure. The scans reproduce figures from papers, and the model has a different viewing protocol from the research participants. The exact checkpoint is unavailable. These measurements apply to particular layouts and readings. Human phone performance and the value of user errors on genuinely ambiguous paths remain open.

## Reproduce

Use Python 3.12 and NumPy. From this directory, run `python3 -E -B prepare.py /path/to/external-directory` and `python3 -E -B analyze.py /path/to/external-directory`. Preparation downloads the pinned 239 MB archive, checks SHA-256, and saves derived arrays in the specified directory. Supply an existing copy named `jaz.zip` there for offline use. Analysis verifies the selected IDs against the saved choices. To rebuild the MIT observer sheets, install Pillow and run `python3 -E -B render.py /path/to/external-directory /path/to/packet`. The diagram uses the original wall coordinates, with a green dot just inside the entrance. The paper's screenshot marks it just outside. All 12 sheets and the instructions regenerated byte for byte on macOS. All 400 source geometries have the recorded path length and number of turns. Independent enumeration verified the pilot count distribution and the cross-person training moment.
