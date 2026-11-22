# Can two seconds of play identify a better cooperative partner?

A chef with a bowl of soup occupies the only square from which you can reach the pot. You have an onion. Get the onion into the pot while the chef takes the soup to the serving counter. The chef reacts to your movements on every tick. If the chef wants to step into your square, you can step aside. The simulator can score both jobs exactly. Your choices reveal how long a particular partner takes to coordinate with a person.

**People could do this quickly once they knew the game.** In the published Overcooked human–AI study, 18 of 19 people approaching from the left and 7 of 10 approaching from the right completed both jobs within 16 ticks. Successful players took a median of 1.20 and 1.50 seconds respectively. **A paused Codex observer passed all six boards.** A five-action script that only knows the starting side passed all six too. [Human–AI study](https://arxiv.org/abs/1910.05789) · [Anonymized trials](https://github.com/HumanCompatibleAI/human_aware_rl/tree/55c37ae04e77f867cf452a0df4c98642d2034027/human_aware_rl/data/human/anonymized)

**Nine short human traces gave little incremental value for choosing a partner.** We gave a selection rule three people per candidate, then evaluated the selected partner with other people who reached the identical left-hand state. The human-informed choice took 9.38 ticks on average, assigning 17 to a miss. Simulated fastest-route players selected a partner that took 8.30 ticks. Pooling the human traces helped a little when forecasting *when* a person would finish. The sample is too small to establish a population effect.

## The two encounters

The original game lasts about a minute per layout. We replayed all 22,452 recorded steps of all 58 people in its six-square kitchen. At every step we recovered the computer's action from the released network and reproduced both chefs' positions, orientations, carried items, loose items, pot contents and delivery reward. We cap the soup timer at its ready value when comparing states, as the policy does, and account for the different reward units in the Python and browser versions. [Original transition rules](https://github.com/HumanCompatibleAI/overcooked_ai/blob/6eaceb0a9a2501f1b9fccbf4c7016d6662ed1108/overcooked_ai_py/mdp/overcooked_mdp.py) · [Deployed policies and browser encoder](https://github.com/HumanCompatibleAI/overcooked-hAI-exp/tree/e8b03f87d3de2debd1fe74c0e8c0e96bb7707085/static)

There were 160 moments with at least 16 ticks remaining where one chef had just picked up soup at the pot and the other held an onion. We required the human to hold the onion and stand immediately left or right of the other chef. On each side, we chose the exact state with the most people in the smallest partner group, breaking ties by total people. Both winning states have the person facing their onion dispenser and the chef facing the pot, with every counter clear. We kept each person's first visit per side. Swapping player indices into a common display order reproduces every step of the selected windows.

| Approach | Occurrences | People completing both jobs | 95% Wilson interval | Median time among successes |
| --- | ---: | ---: | ---: | ---: |
| Left | 37 | 18/19 (95%) | 75–99% | 1.20 s |
| Right | 16 | 7/10 (70%) | 40–89% | 1.50 s |

The median 16-tick window was 2.40 seconds on each side. Seven people appear on both sides, giving 22 distinct people. Each person had the same partner throughout their game. Reaching a specific state depends partly on that partner and on the person's earlier actions. People had already learned the controls, watched the soup cook and could plan before pickup. Their times describe continuation from that instant. A first-time visitor would also need to read the prompt and understand the controls. The published task was to serve soup over the whole round. The two-job deadline here is retrospective.

## What a model or a script can do

A fresh Codex context saw six paused boards with the study's chef sprites, one per side and partner. It could request a picture after any action, without a wall-clock deadline. The prompt identified the player's hat, the two jobs, the controls, the collision rule and the 16-step budget. The reader completed each board on its first run, taking 3–5 ticks. The exact moves are in `analyze.py`. Human players experienced continuous play and had preceding context. The historical results and paused test have different observation and timing conditions.

Starting with a direct step toward the pot, facing up, interacting, then waiting solves all three left boards and one right board. On the right the player initially occupies the lane to the serving counter. Moving down, up, toward the pot, up, then interacting solves **all six in exactly five ticks**. Once supplied with the side, this script uses zero subsequent observations. A stricter tick limit would favor this script over the observed human players.

## Does collecting human traces improve a decision?

Consider a game designer choosing one of three partners for a new person at this handoff. The recorded outcome is completion tick, assigning cost 17 to a miss at tick 16. The candidates come from self-play (SP), population-based training (PBT) and training with a behavior clone of humans (BC). The synthetic tests use these frozen candidates, so some candidates already reflect human training data. The question is whether *additional handoff traces* help.

On the left there are 10 SP, 4 PBT and 5 BC participants, with observed mean costs of 8.6, 8.0 and 9.8 ticks. For each training size we exhaust every balanced selection of distinct people in each group, select the candidate with the lowest predicted mean cost, and evaluate on the remaining people assigned to that candidate. Ties are averaged. Three people per group gives 4,800 overlapping splits from 19 people. The right-hand state has only one BC participant, so it cannot support a disjoint train/test comparison across all three partners. The estimates are descriptive and conditional on reaching the snapshot.

We also forecast the chance of completing by each tick. The last column sums squared errors across the 16 deadlines, averaging over held-out people within each partner and then over partners. This is the continuous ranked probability score for discrete times. Lower is better in both columns.

| Evidence available to the rule | Cost of selected partner, ticks | Time distribution score |
| --- | ---: | ---: |
| Each partner plays a copy of itself | 8.00 | 6.400 |
| Each partner plays all three networks | 9.80 | 4.148 |
| All three networks with simulated delays | 9.80 | 1.947 |
| Shortest route to pot | 8.30 | 5.467 |
| Shortest routes with simulated delays | 8.30 | 1.704 |
| 1 human per partner | 9.20 | 3.363 |
| 2 humans per partner | 9.34 | 2.522 |
| 3 humans per partner | 9.38 | 2.242 |
| Same 9 human traces pooled across partners | 8.80 | 1.753 |
| Equal mix of delayed routes and per-partner human forecasts | 9.26 | 1.827 |
| Equal mix of delayed routes and pooled human forecasts | 8.30 | 1.647 |

The delayed routes vary whether the partner's current cell is treated as occupied during planning, initial delay (0, 2 or 4 ticks) and spacing between inputs (1, 2 or 3 ticks). The delays are design choices. Mixing a shared human forecast into each candidate improves the timing score by only 0.057 and preserves the ordering by construction. A useful next test would randomize the partner at the handoff, include first-time players, and evaluate partner selection on new layouts against these elementary timing models.

## The literal doorway experiment

Miyamoto and colleagues placed seven people in a grid corridor with a partner switching between active and passive strategies. Some states required one player to retreat at a narrow exit. Their paper describes a random move-order artifact and offers the traces on request. The public kitchen data provides a reproducible test of yielding a shared square with known reactive policies. The two tasks differ in geometry and goals. [Corridor study](https://web.sfc.keio.ac.jp/~takefuji/publications/pdf/asmiyamoto.pdf)

## Reproduce

Run from this directory with Python 3.12. Preparation uses requests 2.33.0, pandas 2.3.3 and NumPy 2.3.5. It downloads about 87 MB of pinned public sources, verifies SHA-256 before extraction or decoding, and writes the data and original code to an external cache. Analysis uses NumPy and the cached engine. The optional paused reader uses Pillow 12.3.0. The archive here contains scripts and the model's six action sequences. Participant trajectories, artwork and weights live in the caller's cache under the original sources' terms.

```sh
python3 -B prepare.py /path/to/cache
PYTHONPATH=. python3 -B analyze.py /path/to/cache
PYTHONPATH=. python3 -B play.py /path/to/cache --file /path/to/new/session.json
```

For a fresh reader, supply the following instructions and the generated PNG. Keep code, prior solutions and other files hidden.

> You control the blue-hatted chef in six independent, paused kitchens. Put your onion in the top-center pot while your green-hatted partner delivers soup to the lower-right serving counter. Finish both jobs in as few ticks as possible, within 16. Your partner reacts every tick and may behave differently on different boards. Both players move simultaneously. You cannot swap places or share a square. Both stay put if their moves conflict.
>
> U, D, L and R move one square. Bumping a counter turns you to face it. I interacts with what you face. To deposit an onion, stand below the pot, face up and interact. A period waits. Inspect the PNG and append six action strings to the command, in board order. Each call advances the boards and refreshes the PNG. Use an underscore to leave a board paused. You can view a picture after every tick. Play once using just pictures and instructions. Stop when every board has finished or run out of ticks.
