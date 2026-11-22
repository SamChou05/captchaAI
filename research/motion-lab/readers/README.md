# Paused, closed-loop visual readers

**Three decisions sufficed for every Handoff and Ferry episode.** Signal exposed a specific error. On the five-dock board the observer caught the parcel at the wrong dock in all 12 high-gain episodes. It recognized the overshoot and halved its displacement from center on the second command (median ratio 0.50). The receiver still committed to the outer dock at tick 48. The final command followed the basket there.

| Game | Level 0 / partner 0 | Level 0 / partner 1 | Level 1 / partner 0 | Level 1 / partner 1 | Closed loop | Hold first command throughout | Hold second through finish |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Handoff](../handoff.md) | 12/12 | 12/12 | 12/12 | 12/12 | 48/48 | 6/48 | 31/48 |
| [Ferry](../ferry.md) | 12/12 | 12/12 | 12/12 | 12/12 | 48/48 | 0/48 | 24/48 |
| [Signal](../signal.md) | 12/12 | 12/12 | 12/12 | 0/12 | 36/48 | 35/48 | 36/48 |

For each seed and level, Handoff and Ferry succeeded under **both** partner variants. In Signal both succeeded on 12/12 paired two-dock boards, and only the follower succeeded on 12/12 paired five-dock boards. The two Signal variants change how the receiver interprets the same movement. The variants in Handoff and Ferry change visual cues. Each game uses only 12 independent scene seeds and one observer.

## What the later choices contributed

We replayed the same episodes with several action schedules. Keeping the first command isolates the benefit of later changes. Keeping the second through the finish measures the third command's contribution. A second control keeps the first command and borrows commands two and three from each of the 11 other seeds at the same level and variant. This preserves scheduled changes while breaking the match to the scene. Handoff succeeded on 72/528 of these replays (13.6%), Ferry on 100/528 (18.9%) and Signal on 108/528 (20.5%). These are dependent replays of the same 48 episodes. Replaying the entire schedule from the opposite variant at the same seed and level preserved 48/48 successes in Handoff and Ferry, and gave 24/48 in Signal.

The comparisons show the value of scene-specific commands. The contribution of motion *within* the three-frame observations is still open. The Handoff reader used the arm angle and floor markers at tick 48. The Ferry reader described compensating for the incoming crates. A single latest frame at each decision might supply those cues. A useful next comparison would hold the action opportunities fixed and randomize fresh readers to the latest frame alone or the three-frame history. For Signal, compare the two input conditions on fresh paired docks, using the same player instruction from the outset and measuring how far the second command corrects the overshoot.

## Protocol

One separate Codex subagent per game, each requested with a fresh context. All reported that the broader task messages exposed the seed range and factorial design. Individual assignments, source files, simulator states, and outcome feedback stayed hidden. Readers formed their choices from the PNGs. Each saw 48 episodes per stage, with seed 910001–910012 crossed with levels 0/1 and variants 0/1. Stable four-character codes allowed tracking across independently shuffled stages. Repeated scenes and side-by-side examples allow within-session learning. The run measures paused visual reasoning with unrestricted deliberation. Human performance and real-time latency remain unmeasured.

At tick 0 the reader saw one 360 × 240 frame per episode. At ticks 24 and 48 it saw frames (16,20,24) and (40,44,48), respectively, in chronological order. The selected x ∈ [0,1] was held for the next 24 ticks. All 48 commands were locked before rendering the next stage, which replayed that episode's own history. The 72 updates correspond to 2.4 seconds of game time. The observer saw only save confirmations. In total there were 144 episodes, 432 numerical choices and 1,008 displayed game frames.

The Handoff and Ferry readers received the player instruction from their games. The Signal reader initially received “Steer the parcel to guide the postie to the star. When SIGNAL changes to LAND, bring the parcel into their basket.” After submitting tick 0 and inspecting four tick-24 sheets, it received the updated instruction “Steer the parcel to guide the postie to the star. If they overshoot, ease toward the center. At LAND, steer into their basket.” It submitted ticks 24 and 48 with the hint available. This instruction change limits interpretation of spontaneous correction.

## Reproduce

[responses.csv](responses.csv) has one row per episode with its three raw choices, binary outcomes for the recorded and control schedules, and the number of successful continuations from the 11 other seeds. Run from this directory with Python 3.12, Pillow 12.3.0, Node 22.15.0 and `@napi-rs/canvas` 1.1.1. The script uses the parent directory's bridge and respects `NODE_PATH`, defaulting to `/private/tmp/motion-deps/node_modules`.

```sh
python3 experiment.py check
python3 experiment.py check --pixels
```

The first command replays choices on the current simulator and verifies every result column. The second also compares an aggregate SHA-256 of all 1,008 RGB game frames with the fingerprint from the original reader sheets. Rendering can depend on the font and canvas environment. I checked each frame individually against the current source and reproduced every recorded result.

For a new observer run, set `MOTION_READERS` to a fresh temporary directory. Use `python3 experiment.py init GAME` once per game. Give the observer only its instruction and numbered images from `$MOTION_READERS/blind/GAME/TICK/`. At tick 0 there are four sheets with 12 images each in reading order. At later stages there are eight sheets with six chronological rows each. Submit 48 space-separated positions in displayed order on stdin to `python3 experiment.py submit GAME TICK` at each of 0, 24 and 48. After all readers finish, `python3 experiment.py assemble` writes `responses.csv` and detailed `results.jsonl` in the temporary directory.

