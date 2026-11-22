# Can a visitor’s first move improve a studio’s playtester?

**Pass on Rush Hour as a CAPTCHA.** We tested the idea “Which car would you move first to free the red car?” against recorded human openings. The first car someone touches can reveal a route worth testing. A studio that already models its players gets little additional route coverage from knowing which correct car a visitor picked. The exact solution is computable, and a blinded vision model chose a correct car on 67 of 70 boards. First-time players had substantial difficulty.

## What a studio actually uses

King AI Labs trains agents to predict the moves of its players, runs the agents through new Candy Crush levels, and estimates how often real players will succeed. Its 2018 study sampled 5,500 state–action pairs on each of 2,150 levels, including 4,500 per level for training. On 200 later levels, the average error in predicted win rate was 5.4 percentage points with a tree-search player and 4.9 points with the human-trained agent, using 100 attempts per level for each. The latter reached 4.0 points at 1,000 attempts. King’s production and AI directors described the deployment at GDC 2024. [King study, Table II](https://ieeexplore.ieee.org/abstract/document/8490442/), [full text](https://gwern.net/doc/reinforcement-learning/imitation-learning/2018-gudmundsson.pdf), [King’s GDC session](https://www.gdcvault.com/play/1034366/How-Capcom-Uses-AI-to)

In November 2026, King AI Labs and Microsoft Gaming researchers compared about 110,000 human sessions with 5,000 sessions per automated player in a commercial match-three game. Their model learned through behavioral cloning on production gameplay. It still differed from people in how many cascades its moves produced, particularly in modes that reward chains. The target is the distribution of moves ordinary players make, including mistakes. The studio already collects these observations from its installed player base. Both studies establish an internal use for full gameplay records. External purchasing and the value of a single opening remain open questions. [King AI Labs, methods and results](https://arxiv.org/html/2611.26012v1#S5)

## Would one gesture work for a first-time visitor?

NYU released timestamped gameplay on 70 Rush Hour sliding-block puzzles with nine cars each. The goal is to free the red car’s path to the exit. Participants used a mouse or trackpad, had an hour to solve as many randomly ordered puzzles as possible and could surrender or restart. We used the first recorded board for each of 91 distinct worker identifiers across 94 sessions. This includes people who left the original study early. The touch and release times are measured from the board’s start. A one-tap game, its instructions, touch-screen use and visitor skips still require direct measurement. [NYU study and protocol](https://link.springer.com/article/10.1007/s42113-026-00335-2), [public data and code](https://github.com/WeiJiMaLab/rush_hour/tree/4fef66d3e82b7e59c348616923aa4ed87ad95641)

| Rule for accepting the first gesture | First recorded human attempts | Human passes within 2 seconds | Blinded vision model on the same boards, weighted by human attempts | Exact planner |
|---|---:|---:|---:|---:|
| Touch any movable car | 79/91 (86.8%) | 15/91 | 100% | 100% |
| Touch a car that permits a shortest solution | 42/91 (46.2%) | 6/91 | 92.3% | 100% |
| Make a slide that permits a shortest solution | 27/91 (29.7%) | 1/91 | 84.6% | 100% |

The median first touch was **3.94 s**, and median release was **4.60 s** among recorded actions. A drag started and ended on the same square for 36 people, including 10 who touched a shortest-path car. Two people made no touch. The logs preserve the car on mouse-down, including for zero-distance drags. Eight eventually surrendered their first attempt. An early touch could mean a player was exploring the controls. The historical goal was completing the whole puzzle, which differs from explicitly asking for an optimal opening.

The blind Codex reader saw reconstructions of all 70 starting boards with letters marking the cars and an exit, four boards per sheet. It chose its own best move, predicted a typical player’s first move and estimated their chance of solving. Its own move was legal on 70 boards, selected a shortest-path car on 67 and had a shortest-path displacement on 63. It passed all seven boards where at least 90% of retained people touched an optimal car. Across the first recorded human attempts, only one person passed the car check on a board where the reader failed. Timing is available for people only. The exact planner uses structured board geometry. All comparisons are offline, with one untimed vision model pass and an unspecified model snapshot. [Reader instructions](packet/instructions.txt), [responses](packet/answers.csv)

## What does an accepted tap teach after the studio knows it passed?

We measured a concrete testing decision. A studio can test up to three opening slides on a new board. One board has only two legal slides, which every method covers. Which three would cover the most first moves by independent players? Each target slide specifies a car, direction and distance. The check accepts the car if any legal slide of it preserves a shortest solution. The studio knows the entire set of passing cars before it sees any people. On 17 of 70 boards there is just one, so success already specifies the car.

The historical predictor uses geometry, simulated planning, the blind reader’s best and expected human moves, and player actions from other boards. We average a ridge choice model and boosted trees. We withhold the test player panel and board fold during fitting. On the new board we budget **three attempted gestures**, including failures, empty responses and zero-distance drags. On average 1.74 yield an accepted car and 1.34 yield an accepted swipe. We compare revealing the binary grade for each attempt with also revealing the identity of passing cars. Every comparison uses the same three people. Coverage below is conditional on the test person making a legal slide, averaged equally across boards.

| Information available on the test board | Coverage among retained players | Replication on 50 additional players |
|---|---:|---:|
| Historical model | 69.12% | 66.44% |
| Pass or fail for each car touch | 69.89% | 66.92% |
| Grades and identities of accepted cars | 70.09% | 67.09% |
| All touched cars, including mistakes | 70.26% | 66.66% |
| All full swipes | 70.16% | 67.10% |

**The marginal gain from accepted identities was 0.20 percentage points** (95% interval −1.04 to +1.42). The additional players gave +0.18 points (−1.33 to +2.05). Including every test attempt in the coverage denominator gives 62.60% → 62.80% and 54.32% → 54.33%, respectively. The separate check using the precise accepted swipe gave +0.41 points (−0.87 to +1.77) over its binary grade. A single truly cold car choice from another worker gave +0.04 points (−2.83 to +2.82) over the historical model on the 50 boards with such observations.

An initial test with a weaker historical model and three *legal* donor moves looked promising at 64.88% → 69.25%. The stronger predictor alone reached 69.12% in the final all-attempt protocol. Three unrestricted car choices improved log loss for the legal opening from 1.787 to 1.765 nats (difference −0.022, interval −0.042 to −0.004), with a smaller, uncertain gain on additional players (−0.006, interval −0.026 to +0.012). In the retained group the net +1.14 points of top-three coverage comprised +2.72 points on moves of suboptimal cars and −1.58 on optimal cars. A human player’s mistakes reveal some information about other players’ mistakes. The replication’s net gain was +0.23 points (−3.13 to +3.68). Coverage measures how often the proposed tests would get exercised by real players. Bug discovery and changes to shipped levels remain unmeasured. [Final estimates and intervals](gate.json), [earlier exploratory analysis](exploratory.json)

## Would the labels train a better player or help choose levels?

We also fit a choice policy to 128 first moves from historical boards, withholding both boards and people. We compared it with equally sized samples of interior moves and soft action distributions from synthetic players on the exact same starting states. The outcome is log loss of a held-out human move in nats, with smaller values better. The final synthetic player anticipates that people tend to slide a car to the end of its available space. We introduced that heuristic after inspecting the early results, so its performance on these boards is exploratory.

| Labels for 128 training examples | Opening move loss | Interior move loss |
|---|---:|---:|
| Human car choices projected from legal swipes | 2.141 | 1.955 |
| Full human opening swipes | 1.920 | 1.609 |
| Full human openings selected for shortest-path correctness | 2.704 | 2.015 |
| Full human interior moves | 1.931 | 1.533 |
| Soft labels from a synthetic planning mixture with endpoint preference | 1.920 | 1.628 |

Adding 128 full openings to 512 historical interior moves improved prediction of openings by 0.009 nats (0.002 to 0.015). Interior log loss changed from 1.502 to 1.503. Across 170 pairs of levels matched on shortest solution length, an agent trained on human openings selected a level with a 77.00% first-attempt win rate, versus 76.41% using backward planning (+0.59 points, interval −1.62 to +3.02). The agent ranks levels using exact simulated odds of solving within two extra moves. This is imitation learning and model-based evaluation. An RL environment supplies exact transitions and optimal rewards. The visitor supplies a sample of how an ordinary person acts under the game’s instructions. [Imitation and rollout results](imitation.json)

A stronger difficulty predictor uses historical human completion, geometry, simulated success rates and the vision model’s forecast. It chose a level solved by **79.15%** of independent players. Adding three taps on that very board gave **79.19%** (+0.04 points, interval −0.55 to +0.59). Three complete opening swipes with timing gave **78.87%**. For the stricter goal of solving within two extra moves, eight full trial outcomes on that board improved selection from 24.83% to 27.29% (+2.46 points, interval +0.11 to +5.63). Successful first attempts took a median of 26.77 seconds. This links the studio’s demand for longer play traces to a measured benefit on a specific decision. [Difficulty comparison](difficulty.json), [timings](cohort.json)

## Related evidence about one-choice games

NYU separately asked 40 players to choose one of two candidate moves on four-in-a-row boards. A personalized model fitted to their prior games predicted 58.6% of their choices (standard error 1.0 point). Researchers deliberately selected difficult decisions. The 5, 10 and 20 second time limits in that paper apply to a separate full-game experiment. The public behavioral CSV has 7,126 generalization-game moves and the authors’ analysis notebook reads the two-option results from separate local files. We found the full-game records and the published two-option result, with an item-level replication of that experiment still open. [NYU study](https://www.nature.com/articles/s41586-023-06124-2), [behavioral data](https://osf.io/n2xjm/), [authors’ analysis notebook](https://github.com/basvanopheusden/fourinarow/blob/master/Analysis%20notebooks/old/Generalization.ipynb)

## Study design and reproduction

- Source commit `4fef66d3e82b7e59c348616923aa4ed87ad95641`. The source repository carries the [MIT license](SOURCE-LICENSE.txt). The sha256 of `all_subjects.csv` is `2f34d6af8150c3c7b7fee2632e44a7811ae6c911134e9548640f777347b39207`. The [derived first-response data](starts.npz) use numeric worker groups and elapsed times. The reader packet can be rebuilt from the original board geometry.
- The authors retained 42 sessions, which have 41 distinct worker prefixes. We keep each worker’s earliest retained attempt per board, including surrenders, for 2,213 first attempts and 1,976 legal first drags. The training and rollout analyses use 2,208 attempts after dropping five with impossible **later** transitions. The gate analysis keeps their valid opening records. The cold analysis uses the earliest recorded start across every session of each worker, spanning 50 boards. Novelty here means the person’s first board in this study. Prior familiarity with the game is unknown.
- The replication uses 825 attempts, including 666 legal first drags, from 50 other workers excluded by the original completion or data-quality criteria. We fixed the stronger predictor and gate comparison before scoring this group. It tests new people on the same 70 boards. The historical predictor learns on the other two board folds. The main design is exploratory after earlier comparisons on these boards. All intervals are paired over 2,000 board resamples and common test-person weights, conditional on the fitted models and donor pool. They exclude uncertainty across studios and games.
- The simulator enumerates 483,543 reachable states. A state is solved as soon as the exit path clears, matching the paper’s lengths of 5, 9, 12 and 14. It validates every retained transition used for rollouts. Synthetic controls include uniform, exact, noisy-optimal, shallow forward, an approximation to the paper’s backward subgoal model, a mixture, and endpoint-biased variants. The last variants transfer 75% of probability to the farthest legal end within each car and direction. The posterior after observing first moves assigns prior strength 8 and allocates each observed response proportionally within its known category.
- Three length-stratified board folds and three disjoint test-player panels. The current-board analysis rotates donor and evaluation panels, enumerating all subsets of size one or three up to 256 combinations and otherwise sampling 256. The separate training comparison uses 16 fixed draws of 128 labels per fold and panel. One percent uniform lapse keeps log loss finite. Reported timing thresholds describe observed completion by that time during ordinary play. A timed interface might change behavior.

To reproduce the gate comparison directly, run the following in this directory with NumPy, SciPy and scikit-learn installed.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python3 gate.py > /tmp/rush-gate.json
```

For a complete rebuild, download the [source archive at the exact revision](https://github.com/WeiJiMaLab/rush_hour/archive/4fef66d3e82b7e59c348616923aa4ed87ad95641.zip) and extract its `data/raw_data` folder. In an empty scratch directory run the following with the two indicated paths. The program reconstructs boards and responses, uses the saved blind judgments, fits the policies and regenerates all five JSON reports. The reference run used Python 3.12, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1 and Pillow 13.

```sh
bash /path/to/playtest/run.sh /path/to/extracted/data/raw_data
```
