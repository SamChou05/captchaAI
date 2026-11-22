# Can one direction repair a failed placement?

A small physics game plays an unsuccessful drop. The suggested new task would ask a person to tap an arrow indicating where to move the release point. The engine could test a few distances along that direction and check whether a revised drop reaches the goal. A model could learn a prior for proposing repairs. The original study recorded exact placements and retries. We can retrospectively compress the second placement into an arrow and measure how much information the arrow retains. [Virtual Tools research](https://k-r-allen.github.io/tool-games/) · [Original data and engine](https://github.com/k-r-allen/tool-games/tree/7ecea95efb3d61370779b274292db26728df53ae)

## Decision

**A direction carries useful information about a specific failure. The model supplied a better direction on most of the cases where it mattered.** The human direction found a repair in 38 of 149 validation episodes. Four random legal candidates found one in 17.77% of those episodes in expectation, a human advantage of 7.73 percentage points (95% layout-bootstrap interval 1.67 to 13.57). The advantage on original layouts was 0.75 points (−5.30 to +6.41). Selecting a random direction from another person correcting the same tool on the same board also underperformed the state-specific human direction. The arrow captures some information about the particular starting position.

Only 62 of the 149 validation episodes had any successful shift on the comparison grid. A blinded Codex context, given a storyboard of the failed placement, picked a successful ray for **55 of those 62**. The direction derived from the original human retry worked on **38 of 62**. Both worked on 37 episodes, Codex alone on 18, and the human alone on one. We ran Codex only on the 62 with a feasible correction. For all other episodes every choice would fail. Including these in the denominator gives 36.91% for the model and 25.50% for people. The model was told the radii. People were originally choosing a full position and saw the game play out. A direct human test of the arrow UI remains open.

| Method on the failed state | 292 original episodes | 149 validation episodes |
| --- | ---: | ---: |
| Replay the exact human second placement, one try | 33.56% | 26.17% |
| Test four distances along the human direction | 27.05% | 25.50% |
| Test four random legal points from the grid | 26.31% | 17.77% |
| Test four distances along the Codex direction | — | 36.91% |
| Try all 32 grid points | 43.49% | 41.61% |

**Learning on new layouts.** In an exploratory test, 79 of the human arrows on the original layouts passed the four-distance check. Train a small ranker using those 79 labels and test its unaided direction choice across all 149 validation episodes. It finds a repair in **17.45%**. With one uniformly sampled, equally successful automatic direction at each of the same 79 training states, the ranker reaches **20.66%** averaged over 100 draws. Human minus synthetic is −3.21 points (95% interval −8.95 to +1.58 across validation layouts). On 58 of the 79 states, more than one direction works. Training with every simulated outcome on the original rooms reaches 24.16%. Selecting the direction with the most legal positions reaches 21.97%. The limited ranker uses initial geometry and legality, with no motion history, and the test covers ten layouts. These results give little reason to prioritize collecting human arrows for this learner. This measures supervised action ranking in a resettable environment with binary rewards.

**The longer task was already hard for people.** On 28 rooms, a separate blinded Codex observer placed a tool and specified its release point with no retries. It solved 21 rooms, including 7 of 10 validation rooms. People solved 493 of 1,722 first attempts (28.63% by episode, 27.48% averaged equally across rooms). The median time was 8.716 seconds, and just three successful first placements were recorded within three seconds. Human participants had practiced on two rooms and an open playground. The observer saw a static image with the available tools and rulers and had unrestricted time. Each observed model result uses one fresh default Codex context, exact checkpoint unavailable. [Paper and methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC7703630/)

## Protocol before scoring

Select the 28 layouts distributed with the study. The human logs include three additional layouts absent from the pinned engine. Start with the first failed placement in a participant’s first attempt at a layout. Retain the episode if attempt 1 (the second attempt) uses the same tool and changes position. This yields 292 original and 149 validation episodes. The second attempt is observed after feedback on the first. Its exact outcome is a reference. The directional labels are derived from full actions. A person making an arrow choice after watching someone else’s failure could behave differently.

Round the displacement to the nearest of eight compass directions. Test four candidate release distances (15, 45, 90 and 180 units on a 600 × 600 board), rounding offsets to whole units while preserving the original fractional start position. The primary outcome is whether any legal candidate along the indicated ray succeeds. Compare with the probability of at least one success from four uniformly sampled legal candidates without replacement from the same 32 points. The generator detects illegal positions before simulation. Also compare with one uniformly chosen ray, and a ray sampled from other people who moved the same tool on the same board. Retain episodes with no solution in the grid. Score the validation layouts separately and report both episode-weighted and layout-weighted means. Resample layouts for a paired uncertainty interval. This tests whether a directional hint adds value on that failed state. A policy that improves on new layouts would require an additional training experiment.

The original human actions included tool selection and exact positioning. Their timing includes the replay and preparation for the next attempt. Human performance at choosing an arrow, timing of a one-tap version and any verification value remain unmeasured.

## Methods and reproduction

The conditional study covers 441 of 1,229 first failures. Players who changed tools, repeated a position or had no second action are outside its scope. Median intervals between the two recorded actions were 8.01 s in the original rooms and 8.90 s in validation. The simulator tests up to four placements after the direction is chosen. The exact human second placement gets one test. Among the 441 second placements, two are classified as illegal by the replay and both were logged as failures. All binary outcomes reproduce. Initial coordinates include fractions, which matter for some outcomes.

The ranker uses 12 features per direction. These include its horizontal and vertical components, legality of the four candidate radii, and minimum distances to target bodies, the goal and movable objects. A second distance measures horizontal alignment plus how far below the object the tool would start. Center features by episode, standardize on training data, then fit ridge regression with penalty 10 to the chosen direction. In the full synthetic condition use all successful directions as binary targets. Select the highest scoring legal direction and split ties uniformly. Evaluation probes the four radii for each choice. No validation-success labels enter the ranker. The 10,000-draw intervals resample whole rooms, conditioning on the fitted policies and participant records.

Run from this directory with NumPy, Python 3.12 and Node 22. A source checkout refers to `k-r-allen/tool-games` at `7ecea95efb3d61370779b274292db26728df53ae`. The upstream data and physics engine are used locally. The two Launch names in the original logs correspond to the opposite named JSON files, verified by replaying the logged outcomes. One repeated participant–room first action is counted once.

```sh
python3 analyze.py
python3 -B learn.py /path/to/tool-games
python3 replay.py /path/to/tool-games
python3 -B packets.py /path/to/tool-games
```

- `placements.csv` contains one row per eligible correction with original log line numbers. Coordinates use the native bottom-left origin. The grid has eight directions in the order E, NE, N, NW, W, SW, S, SE, each with four radii in ascending order. A dash denotes illegal, 0 a legal failure and 1 a success. `replay.py` verifies all 14,112 candidate outcomes against the recorded CSV and also checks the original actions. Use `--write` to regenerate it.
- `first-shot.csv` contains the 28 model placements in screen coordinates with the origin at the top left. `packets.py` verifies all 28 model and 1,722 human outcomes. `model-directions.csv` contains the 62 direction choices with neutral trial ID and source line in the validation human log.
- To recreate the blinded PNGs, run `python3 -B packets.py /path/to/tool-games --render /path/to/output` with `@napi-rs/canvas@0.1.100` available on `NODE_PATH`. The rendered steering packet contains all 149 episodes. The blinded observer saw the 62 listed in `model-directions.csv`, in ID order, with the objective and frames at nominal simulator times 0, 0.5, 1.5 and 4 seconds. The images reconstruct the failure in the published engine. The original human feedback was interactive. All 177 images were reproduced byte for byte after generation.
