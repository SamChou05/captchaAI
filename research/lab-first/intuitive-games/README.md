# Can one move teach a game lab how people will play?

**Yes for the distribution of opening moves. The gain had little effect on predictions of enjoyment or balance, and the verification rules favored automation.** Across 40 new grid-game designs, people put their first stone in a central cell **46.3%** of the time. The published Intuitive Gamer predicted **11.3%**. Training on 128 actual openings from other players and board dimensions raised the forecast to **40.1%**. A simple geometric policy predicted **44.8%**. With that policy as its starting point, the human-trained model improved opening log loss from **2.721 to 2.539 nats**, reduction **0.181 [0.112, 0.262]**. When we used the learned openings to simulate the rest of each game, outcome Brier moved from **0.55199 to 0.55187**. [Opening predictions](moves.json), [stronger controls](history.json), [outcome simulation](balance.json)

## What the participants actually did

Collins and colleagues tested whether lightweight simulated play explains what people expect from novel connect-K games. The designs vary grid size, number of pieces in a row, whether diagonals count, whether completing the line wins or loses and how many pieces each player places on the first turn. The authors report that simulation features explain **57%** of variance in expected fun across 121 designs, close to **60%** split-half reliability. Their model explains **72%** of variation in first-player payoffs in subsequent live play. These are the authors’ results using behavioral data to evaluate cognitive models. The release lets us test what a *small additional purchase of actions* could teach such a model. [Nature paper](https://www.nature.com/articles/s41586-026-10722-1), [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13372689/), [source records](https://github.com/collinskatie/intuitive-game-reasoning/tree/9e52b3acf1a95f81e20d2e4644b01c219557e81e/human-data)

| Response | Original experience | Measured time on the novel played designs |
|---|---|---|
| Anticipated fun or advantage | Read rules and optionally experiment on a scratchpad, then move a slider. The interface required 60 s of consideration. | Median reading plus answering **73.97 s** for fun and **82.08 s** for advantage. |
| Opening move | Read rules for ≥5 s, then place a stone against a live opponent. A win carried a bonus. | Median **3.64 s** from the start of play to the first stone. **500/748** timed openings were within 5 s of play starting. |
| Post-play fun | Finish a match and judge how fun a new match would be. The release sets a 30 s delay before the sliders appear. | Median recorded round duration **146.3 s**. |
| Predict the next move | Read rules for ≥5 s, watch a replay at 2 s per move, then allocate five clicks among legal cells when it pauses. | Median **14.71 s** for the full prediction response. |

The live experiment paired **302 people in 151 arenas**. Each pair played familiar tic-tac-toe and five novel variants. The release has 906 matches. Two have empty sequences and two have simultaneous multi-cell changes, leaving **902 matches and 9,875 single-cell moves**. Our novel-game evaluation has **751 openings and 7,952 later moves**. We used the untrimmed release and kept every valid move sequence. The paper additionally filters some participants and rating outliers for its analyses. Three sequences have an inconsistent number of timing entries and are excluded from timing. We follow the authors’ indexing after the initial empty-board timestamp. A first visit to a standalone game, skip rate, rule comprehension and enjoyment of a one-move interaction still need observation. The authors added explicit line directions after pilot users had trouble interpreting some rules. [Original protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC13372689/), [timing alignment](https://github.com/collinskatie/intuitive-game-reasoning/blob/9e52b3acf1a95f81e20d2e4644b01c219557e81e/analysis/post_experience_judgement_analyses.ipynb), [live interface delays](https://github.com/collinskatie/intuitive-game-reasoning/blob/9e52b3acf1a95f81e20d2e4644b01c219557e81e/human-exp-interfaces/human-human-play-exp/client/src/Constants.jsx)

## Which action will a new player choose?

Fit a log-linear model of legal actions with the published intuitive, expert and depth-three action scores, spatial features and proximity to existing pieces. The prior is the Intuitive Gamer with a 5% uniform lapse. Hold out every design of the same board dimensions and every match from the same player pair. Each test player is absent from the source fits. Each design has equal weight, then each match within a design and each eligible move within a match. We average ten acquisitions of 128 matches per fit.

| Training or prediction policy | Opening NLL ↓ | Later NLL ↓ | Opening top choice |
|---|---:|---:|---:|
| Published Intuitive Gamer | 3.191 | 3.353 | 33.2% |
| Intuitive Gamer with 5% lapse | 3.197 | 2.533 | 33.2% |
| Equal mixture of center and uniform | 2.726 | 3.233 | 34.9% |
| 128 human opening actions | **2.571** | 3.080 | 37.0% |
| One random-stage action from each of 128 matches | 2.939 | 2.273 | 36.0% |
| First three moves from those matches, ~382 labels | 2.724 | 2.295 | 37.4% |
| Full matches, ~1,483 labels | 3.011 | 2.243 | 35.8% |

The opening-only head beat the center/uniform mixture by **0.156 nats [0.053, 0.252]**. Its Brier was **0.827** versus **0.825** and its top-choice gain was **2.19 pp [−0.97, +5.79]**. Using the same states with synthetic intuitive, depth-three or expert labels gave opening NLL **3.191, 3.142 and 3.509**. In a separate budget sweep, **1, 8, 32 and 128** real opening actions yielded **4.663, 3.043, 2.641 and 2.570**. A single observation contributes to a pooled model. The head fitted to one total observation overfit. When the lab already had 128 other players’ openings, buying 128 more changed NLL **2.560 to 2.556**, difference **−0.004 [−0.021, +0.011]**. [Primary comparisons](moves.json), [budgets and historical data](history.json)

A stronger fixed opening policy equally mixes exact-center, exponential center-distance and uniform choices. It gives **2.721** NLL. Adapting that policy using 128 human openings gives **2.539**. Its Brier improvement is **0.0079 [−0.0049, +0.0200]** and its top-choice improvement **2.26 pp [−0.32, +5.13]**. After the opening, a mixture of the published policy and a preference for cells beside existing stones gives **2.221** NLL. Adapting it with 128 random-stage moves gives **2.223**, difference **+0.002 [−0.016, +0.019]**. The benefit of opening data is specific to predicting where beginners start. [Heuristic definitions](history.py)

**Predicting an observed move.** The independent watch study contains 4,710 five-click responses on 240 novel-design boards from 314 people. We infer the first surviving selection from the order of cell keys in the saved count object. The interface inserts keys as cells are first selected and permits clearing the allocation. The processed records omit an independent click-by-click timestamp trace, so the first surviving cell is a proxy and earlier discarded selections are unknown. The first retained cell matches the actual next move **24.90%** of the time, a random click from the five **21.90%**, and their most frequent cell **22.86%**, versus **38.19%** for the Intuitive Gamer. People were asked where the player *should* move. Training on one retained cell per board yielded later-move NLL **2.312** versus **2.344** with the full five-click distribution on the same boards, and **2.445** when spending the same click budget on one fifth as many five-click responses. The independent adjacency heuristic reached **2.221**. The single-click projection is a retrospective comparison. [Watcher interface](https://github.com/collinskatie/intuitive-game-reasoning/blob/9e52b3acf1a95f81e20d2e4644b01c219557e81e/human-exp-interfaces/watch-play-exp/task.js), [results](gated.json)

## Can a useful action also verify the player?

| Rule on novel positions | People | Published expert top choice | Exact rule |
|---|---:|---:|---:|
| Place a stone in an empty opening cell | 751/751 | 100% | 100% |
| Choose a minimax-optimal move where some legal moves are worse | 340/520 (65.4%) | 88.5% | 100% |
| Same rule with multiple optimal choices | 158/232 (68.1%) | 87.9% | 100% |
| Take an immediate win when available | 510/695 (73.4%) | 100% | 100% |
| Same rule with multiple winning cells | 151/194 (77.8%) | 100% | 100% |

The legal-move rate is conditional on recorded placements, and the interface enforces legality. Exact minimax is restricted to positions with at most ten vacancies. Among **113 openings** on boards small enough to solve, **36** from two designs had a proper subset of moves preserving the best outcome. Each had a **single** optimal cell. People selected it **16/36** times, and choosing the center selected it **36/36** times. Every other solved opening accepted all legal cells. Thus on this tractable set, passing the restrictive opening rule discloses an already known cell. Large openings are outside the exact solve.

Later in a match, multiple equally good moves leave room for a preference. On the 232 positions with multiple optimal choices forming a proper subset, the median action interval was **5.19 s** and **81/230** timed responses passed within five seconds. Training on about **77 passed moves from 112 attempts** gave **1.148** NLL for predicting which optimal answer a different passing player chose on other boards. Uniform over the optimal cells gave **1.189**, difference **−0.041 [−0.221, +0.146]**. For multiple immediate wins, training with about 81 passes gave **0.767** versus **0.800** uniform, difference **−0.033 [−0.119, +0.076]**. The expert finds an immediate win every time. [Rules and results](gated.json), [exact solver](solve.py)

## Does learning openings change which games a designer should build?

**Simulate from the learned opening.** For each opening cell, grouped by board symmetry, simulate 256 continuations with the original Intuitive Gamer. Integrate the estimated conditional outcomes against the original or learned opening probabilities. The subsequent play policy is identical. On 751 real matches the three-way Brier for first win, draw or second win was **0.55199** with the published opening distribution and **0.55187** with the 128-label head, difference **−0.00012 [−0.01272, +0.01691]**. A fixed radial prior gave **0.55094**. Mean absolute error of design-average signed payoff rose from **0.16768 to 0.17709**. If the lab observes the actual opening of that specific match before predicting its result, Brier becomes **0.53900**, difference **−0.01300 [−0.04639, +0.02277]**. The uncertainty conditions on the simulated continuations. [Simulation method](simulate.py), [balance comparison](balance.json)

**Give the lab a pilot on the candidate design.** A separate comparison predicts mean post-play fun and signed payoff across three disjoint panels of player pairs, rotating historical outcome, pilot and evaluation groups. The pilot can reveal one opening on the candidate design. The learned relation between pilot signal and outcome comes from other board dimensions. The baseline has published simulation features, GPT-o1 estimates and rules. The fun targets contain 755 individual post-play ratings across the 40 designs. The payoff target assigns +1 to a first-player win, 0 to a draw and −1 to a second-player win. Here the outcome is a held-out *panel mean*, which is noisier than the full design mean used above. [Design protocol](DESIGN.md), [results](design.json)

| Extra observation on that design | Fun MAE, 0–100 ↓ | Payoff MAE ↓ |
|---|---:|---:|
| None, joint automatic model | 10.70 | 0.3164 |
| One opening | 10.74 | 0.3151 |
| First three moves | 10.79 | 0.3167 |
| A complete match | 10.83 | 0.3173 |
| One pre-play judgment after ≥60 s | 10.71 | 0.3158 |
| One post-play fun rating or match outcome | 10.68 | 0.3157 |

The first opening changed fun MAE by **+0.045 [−0.082, +0.156]** and payoff MAE by **−0.0013 [−0.0092, +0.0069]**. The simpler simulator-feature model achieved **10.05** fun MAE, and the direct simulator **0.3060** payoff MAE. Selecting the 20 best designs by the joint model yielded mean held-out fun **57.72/100**, or **57.71** with one opening. Direct GPT-o1 selection yielded **59.10**. The 40 related designs limit precision. The reported effects concern the specific features, sample budgets and evaluation models here. A demonstrated gain in human opening likelihood has yet to translate into better design choices.

## Reproduction

Use Python 3.12 with NumPy and SciPy. The compact state file contains anonymized arena and player indices, the actual board and action, recorded time, watcher click allocations and the three published model distributions. The legal cells are ordered row-major. The first entry in each derived watch list identifies the first saved key of the final distribution. The remaining list groups repeated clicks by cell. The simulation inputs include actual match outcomes and ratings, design-level source summaries and simulated continuation distributions. [Human data and original code, MIT](https://github.com/collinskatie/intuitive-game-reasoning/tree/9e52b3acf1a95f81e20d2e4644b01c219557e81e), [model simulations, CC BY 4.0](https://zenodo.org/records/21348139), [prespecified analysis](PLAN.md)

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=2
python moves.py
python history.py
python gated.py
python design.py
python balance.py
```

For a full rebuild also install requests and numba. The data fetch uses the pinned GitHub revision and selected Zenodo byte ranges with CRC and SHA-256 verification. The selected model files occupy about 645 MB uncompressed. Original policy predictions average over the released simulation runs after applying temperature-one softmax. The accelerated simulator reproduced all 9,875 published local distributions within **3 × 10⁻⁸**. The exact solver matched an independent exhaustive implementation on all **1,172** familiar tic-tac-toe positions. Of 647 completed lines in the live records, 646 agree with the signed match result. One full-board final move in a double-placement variant has a recorded draw despite a completed line. We preserve its recorded draw for outcome evaluation. The paper’s fitted models and task choices were developed with the original study in view. The supervised fits here use newly defined splits. [Pinned inputs](sources.json)

```sh
python remote.py
python extract.py
python solve.py
python simulate.py
python -c 'import design; design.prepare()'
```

Run the five analysis scripts after rebuilding. Paired intervals use 1,000 resamples of designs and arenas, conditional on fits and cohorts. The move comparisons use exponential weights for designs and player pairs, normalized within design. The design pilot comparisons resample designs, reweight recipient arenas and reselect the top half. Pilot choices and historical fits stay fixed during these resamples. The strongest heuristic controls and the conditional-payoff simulation were added after the primary findings. A clean source rebuild reproduced the analysis outputs.
