# Can a new player find the object that responds to their movement?

**Test the first encounter directly in the game.** In a two-dot study with 2.5 seconds of motion, **71/94 people (75.5%)** identified the responsive dot on their first *recorded, completed* high-control trial. Everyone had practice first. Filtering participants by how well they did on those same trials raises the estimate to 93.9%. In a separate three-dot study, a few participants’ motion traces provided little extra information about which settings other people would find legible. Both datasets help define the experiment to run. Neither measures the new game’s first-use success rate.

## Two dots with a fixed viewing interval

One dot moves partly in response to the mouse. The other follows its own trajectory. The target is known, and the participant reports which dot they influenced. The high-control “catch” trial adds 25% of the mouse displacement to the target’s motion. In the short condition, the interactive display lasts 2.5 s, followed by a 0.5 s blank and separate questions about the dot and confidence. Each answer has a two-second deadline. The release contains the choices and trial indices, without response times or trajectories. [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7751868/) · [Author’s public data and task code](https://github.com/ShiyunCMC/FMD_public/tree/837be2ffdea844641e48c1e3579a39d5e36751a9) · [Title correction](https://pmc.ncbi.nlm.nih.gov/articles/PMC7906354/)

| Study | First recorded completed catch, correct with 95% Wilson interval | First completed main trial at any gain |
| --- | ---: | ---: |
| MTurk, 2.5 s | 71/94, 75.5% [66.0%, 83.1%] | 65/94, 69.1% |
| MTurk, 4 s | 67/97, 69.1% [59.3%, 77.4%] | 66/99, 66.7% |
| Independent Prolific replication, duration uncertain | 177/195, 90.8% [85.9%, 94.1%] | 167/195, 85.6% |

The replication's published methods specify 4 s of motion. Its archived experiment sets the main and practice stimuli to 2,500 ms in `dot-trajectory-task.js` (lines 448 and 201). The released choices omit realized exposure time. The original short experiment’s publication and code both specify 2,500 ms. [Replication paper](https://par.nsf.gov/servlets/purl/10542092) · [Archived experiment](https://zenodo.org/records/8173285)

The first two rows include all 94 and 99 participants in the release, including those the paper excluded. Two in the 4 s condition have no recorded catch. The paper retained 54 and 53 participants respectively after applying catch, confidence and sensitivity filters. Applying just the ≥60% catch-accuracy filter yields 62/66 (93.9%) for the first short-condition catch and 58/60 (96.7%) in the longer condition. These filtered figures are conditioned on the outcome under evaluation. The studies used separate cohorts, so their differences cannot isolate exposure duration.

The five practice trials started at 25% control and repeated if fewer than four were correct. The public data omit completed practice trials. The 2.5 s release contains 440 aborted trials across 82/94 people before their first recorded completed main trial. The code marks timeouts on either question as failures and overwrites the gain with −1. This prevents reconstruction of whether a participant identified the dot in the very first trial. In completed trials the CSV encodes a correct answer as 1 and an incorrect one as NA with a valid key press. The Prolific release explicitly omits practice and timed-out trials during conversion. [Replication](https://par.nsf.gov/servlets/purl/10542092) · [Raw data](https://osf.io/753c2/) · [Conversion script](https://github.com/apex-lab/agency-battery-analysis/blob/7ff15db5553be84a5cb8913e0009d4531670b069/to_bids.py#L130)

## What the first 2.4 seconds of motion predict

A second dataset records touchpad input at 60 Hz, the controlled dot and the chosen dot. Children aged 5–16 controlled one of **three** dots with different amounts of directional influence. All three followed the participant’s movement speed. The gain has a different meaning from the two-dot study. Of the original 200 participants, 167 recordings survived an equipment failure. Each has 42 trials after six practice trials. At the first test of full control, **153/167 (91.6%)** identified the target. At 80% control, **143/167 (85.6%)** did. The median recorded trial lasted 10 s, the time limit. Experimenters could end trials early after a response. The raw files contain movement deltas and outcomes, with no trajectories or noise segment identifiers for the three displayed dots. A matched visual replay requires those missing signals. [Original protocol](https://www.nature.com/articles/s41598-022-21827-8) · [Data provenance and later analysis](https://link.springer.com/article/10.1007/s12559-025-10475-5) · [Raw files](https://osf.io/7y2m4/)

**Within-trial prediction.** The outcome is whether the participant eventually identifies the responsive dot within the study protocol. Use the first 144 consecutive movement frames, excluding 458/7,014 trials with a shorter recording. The table shows Brier score on held-out participants. Lower scores mean more accurate probability forecasts.

| Training people | Mean training trials | Gain alone | Gain + activity | Gain + full motion | Gain + shuffled motion |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5, first eligible trial per gain | 35 | 0.18117 | 0.18175 | 0.18303 | 0.18277 |
| 10, first per gain | 70 | 0.18063 | 0.18147 | 0.18273 | 0.18227 |
| 20, first per gain | 139 | 0.17898 | 0.17968 | 0.17985 | 0.17925 |
| 20, all eligible trials | 784 | 0.17583 | 0.17447 | 0.17376 | 0.17325 |

With 784 trials, full motion improved Brier over gain alone by 0.00207 [0.00057, 0.00356] and over activity by 0.00071 [0.00002, 0.00142]. Permuting movement directions within each gesture preserved performance. This control retains the speed sequence and direction distribution, disrupting their temporal relationship. It limits the evidence that fine temporal order matters. Predicting eventual success from 2.4 seconds of motion leaves open whether a player could have answered correctly at 2.4 seconds.

**After a successful trial.** Among 143 participants with a correct first full-control response and 144 motion frames, ask whether their movement on that single trial predicts their 1,930 later responses at 40%, 50% or 60% control. With 20 training participants, gain alone scored 0.17784. Adding the earlier successful movement scored 0.18026, a deterioration of 0.00242 [0.00005, 0.00504]. The same passed gesture is reused for each subsequent prediction for that person. This test gives little reason to collect a passed gesture for personalizing later sensitivity at this budget.

## Reproduce

Run `python3 -E -B analyze.py` from this directory with NumPy and SciPy installed. It verifies the source checksums, reads the public archives in memory and prints aggregate statistics. For offline use, supply `--source-dir /path/to/inputs` with the four files named in [sources.py](sources.py). Fresh downloads and offline inputs give identical results. The project contains only code and aggregate results.

Use a linear prior interpolating between one-in-three chance and perfect reliability as gain increases. Fit a ridge correction with fixed penalty 100, using gain indicators alone, then adding activity (moving fraction, log mean speed and log speed SD), then direction and path features (net displacement, horizontal movement, turning, reversals, spatial extent). Standardize using training data, limit standardized inputs to ±3 and clip probabilities to [0,1]. For each of five participant-disjoint folds, draw 5, 10 or 20 training participants 20 times, with nested budgets. Average Brier over trials per person and draws, then weight people equally. Intervals resample held-out people 10,000 times, conditional on fits and folds. They omit training-sample uncertainty. The exploratory analysis followed a larger-sample investigation of the same dataset.

For the motion game, log the first round before feedback or a tutorial. Count every start, including timeouts, and measure completion time separately from the animation duration. Randomize how strongly a character responds. Ask whether trajectories collected at one setting help choose a setting that fresh players can identify quickly beyond predictions from the known gain and simple activity measures.
