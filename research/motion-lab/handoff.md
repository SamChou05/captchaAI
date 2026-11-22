# Catch the Handoff

A little mail robot looks up, winds its wrist and passes an orange parcel across a counter. Slide the blue glove underneath it. The direction of the loaded arm becomes informative during the wind-up. A glove already moving toward the correct side has time to reach a far bay. The robot also reaches toward the glove, so moving differently changes the pass itself. [Frozen game source](handoff.js)

## What the trial measures

Does a receiver use the loaded wrist early enough to catch a far pass when the robot glances toward another bay? Compare aligned and diverted gaze for the same seed, recording glove position at ticks 24 and 48 and the eventual catch. The paired variants share the same nominal bay, timing, reach and response to each possible action history. The diverted look may still point in roughly the right direction if the alternative bay lies on the same side. At level 1 the robot’s empty arm also reaches outward during preparation. This affects visual selection while leaving the loaded arm’s motion and all physics identical.

The live mode offers a new glove position each tick. The three-action mode holds a requested position for each of three 24-tick intervals. Both modes run the same 72 physical updates, with the same movement bound, corresponding to 2.4 seconds at 30 Hz. A comparison between them changes the frequency of decisions. Frame-based model observations and continuous human play can also differ in viewing time and input latency. The most informative comparisons hold the observation and action schedule fixed.

## State and answer

- The seed selects one of five bay centers at x = 44, 112, 180, 248 or 316, adds uniform jitter from −5 to +5 pixels, and positions the robot between x = 148 and 212. It also picks a different bay for the diverted look and a side for the empty arm. `create(seed, level, variant)` initializes the glove at x = 180. The same integer seed reproduces the same scene.
- Each `step(s,x)` advances one tick toward the requested absolute coordinate `360*x`, clipped to [22,338]. The glove travels at most 3.6 px/tick. On ticks 15–54 inclusive the robot updates its aim after observing the new glove position. It shifts 12% of the way toward `nominal + clamp(0.26*(hand − nominal), −16, 16)` each tick. The evolving aim affects the robot’s lean, loaded wrist and eventual landing. The two variants reach exactly the same destination under a replay of identical actions.
- The robot initially glances at the nominal bay (variant 0) or a different bay (variant 1). It turns its face toward the actual offer over ticks 28–46. The wrist winds back early and extends along the true pass line. From tick 29 through release, a line through the shoulder joint and parcel center intersects the catch rail at the current aim. The observer can exploit this cue in a single snapshot.
- At tick 54 (1.8 s) the robot releases. Its grip retracts while the parcel flies for 18 ticks along a path ending at `(aim,191)`. The landing freezes at release. At tick 72 a catch requires horizontal error ≤18 px. The glove can travel 64.8 px during flight. Tick 72 is terminal.
- `result(s)` returns the catch, final absolute error, glove position, nominal destination, actual landing, signed adjustment, zero-based bay and total glove travel in pixels. `read24` and `read48` are absolute distances from the glove to the nominal destination at those ticks. `releaseError` uses the actual landing. The privileged `control(s)` points toward the nominal bay before release and the frozen landing afterward. Scored observers receive only the rendered scene and the instruction.

## How early must the receiver move?

We tested seeds 0–9,999. Start at center and wait, then use the privileged controller through the deadline. Waiting until tick 24 caught all 10,000 parcels. Waiting until tick 48 or tick 54 caught 5,978, exactly the three inner bays. The latest successful start tick varies with jitter. A start at tick 43 means the first movement happens on the update from 43 to 44.

| Bay | Trials | Latest start, responsive | Latest start, rigid | Caught after waiting until release |
|---|---:|---:|---:|---:|
| Left edge | 2,050 | 42–45 | 37–40 | 0/2,050 |
| Inner left | 2,014 | 61–63 | 56–59 | 2,014/2,014 |
| Center | 1,957 | 72 | 72 | 1,957/1,957 |
| Inner right | 2,007 | 61–63 | 56–59 | 2,007/2,007 |
| Right edge | 1,972 | 42–45 | 37–40 | 0/1,972 |

For the outer bays, a receiver parked at center must begin moving **300–400 ms before release** in the responsive game. In the three-action schedule that means choosing the correct side by the second action at tick 24. Anticipation can also consist of following the held parcel as it moves outward during preparation.

## Does the robot’s response matter?

The controls below read exact drawing coordinates or private state. They quantify what information is sufficient. The rigid counterfactual resets `aim = nominal` after every update and reruns the same policy on the resulting motion. Percentages cover the same 10,000 seeds in every cell.

| Policy | Responsive | Rigid |
|---|---:|---:|
| Hold center | 19.57% | 19.57% |
| Privileged destination, live or three actions | 100% | 100% |
| Continuously aim at the parcel’s present x | 94.07% | 84.37% |
| Aim at parcel x from 3 ticks ago (100 ms) | 82.46% | 72.19% |
| Aim at parcel x from 6 ticks ago (200 ms) | 58.81% | 49.43% |
| Aim at present parcel x at ticks 0, 24 and 48 | 21.55% | 18.75% |
| Hold center, then extrapolate the loaded wrist at ticks 24 and 48 | 100% | 100% |

Responsive aiming improved instantaneous tracking by 9.70 percentage points when the controller adapted to each game. Holding the responsive run’s glove trajectory fixed and scoring its final position against the rigid destination instead yielded 56.20% catches. The average absolute shift of the landing was 11.53 px under that policy. The two comparisons answer different questions because a tracker responds to changes in the parcel’s path.

Simple tracking succeeds on most trials with continuous, instantaneous control. An observer who can locate the shoulder and parcel in two snapshots can also succeed on this bank by projecting their line to y = 191. The gameplay therefore supports a test of cue selection and anticipation under restricted actions. Demonstrating a benefit from temporal order requires an additional comparison between ordered motion and the last still frame under the same action schedule. Human catch rates, cue effects, enjoyment and the value of collected trajectories require direct measurement.

## Verification

We checked deterministic results across paired variants and levels under identical input traces, bounded movement, absence of early success and terminal-state stability for 10,000 seeds. We inspected a rasterized sequence at ticks 0, 12, 24, 48, 62 and 72, including the held arm, airborne parcel and final glove catch. To repeat the waiting control from this directory with Node, run the following.

```sh
node - <<'JS'
require('./handoff.js');
const game = globalThis.MotionGames.handoff;
for (const start of [0, 24, 48, 54, 72]) {
  let catches = 0;
  for (let seed = 0; seed < 10000; seed++) {
    const s = game.create(seed, 0, 0);
    for (let t = 0; t < 72; t++) {
      game.step(s, t < start ? 0.5 : game.control(s));
    }
    catches += Number(game.result(s).success);
  }
  console.log(start, catches);
}
JS
```

To reproduce the tracking controls in a temporary copy, expose the internal `pose` function on the game object. Before each update, record the current pose. Target `pose.boxX / 360` using the current, 3-tick-old or 6-tick-old pose (use tick zero for earlier times). For the wrist control, extrapolate the line through `(pivotX,pivotY)` and `(boxX,boxY)` to y = 191 and divide its x by 360. Hold each target until the next scheduled decision. Use the same seed range and both aim conditions.
