# Three-window pixel controls

Each cell gives successes out of 12 for (level, variant) **00, 01, 10, 11**, respectively. These conditions reuse the same 12 evaluation seeds.

| Game | Fixed center | Follow | Calibrated |
|---|---|---|---|
| Handoff | 3, 3, 3, 3 | 3, 3, 3, 3 | 12, 12, 12, 12 |
| Ferry | 0, 0, 0, 0 | 12, 12, 12, 12 | 12, 12, 12, 12 |
| Signal | 0, 0, 0, 0 | 12, 12, 12, 0 | 12, 12, 12, 12 |

[All 432 trials](trials.csv) include the three actions, success, and a game-specific error metric. Stationary and moving policies used the same observations. At ticks 0, 24 and 48 the bridge renders frames from 8 ticks earlier, 4 ticks earlier and now, clamping to tick 0. The command is held for 24 ticks. The [policies](policy.py) use the latest image in each window. Handoff also remembers the initial parcel position. Only the harness sees seed, level, variant and terminal scores. It requests the exact prefix already played. The comparison measures controller sufficiency in the simulator. Human difficulty and generalization to new artwork or physics remain open.

- **Handoff.** Follow tracks the parcel. The calibrated rule extrapolates displacement from its starting point by factors of 4.14 and 2.3 at ticks 24 and 48. Mean landing error falls from 39.39 to 1.19 px. All four conditions produced identical actions and outcomes within each seed.
- **Ferry.** Follow measures the crate centroid relative to the deck axis and places the weight at the opposite offset. Scaling the offset by 1.4 reduces mean strain from 0.29 to 0.12. Both use the current frame alone. Variants produced identical actions and outcomes within each level and seed.
- **Signal.** Follow aims at the star, then the basket. The calibrated rule watches for basket overshoot at tick 24 and corrects the signal to one third of its initial displacement if the overshoot exceeds 0.07 of the screen width. It aims at the star at tick 48. The level-1, variant-1 failure of follow made this correction useful.

## Reproduce

We inspected development renders and terminal diagnostics, tuned the scalar gains on seeds 1001–1010 and checked all conditions on 1001–1020. We recorded policy checksums before evaluating seeds 910001–910012. All 432 outcomes replayed exactly. The archived harness uses relative paths. Run from this directory with Python 3.12, NumPy, Pillow and Node 22. Set `NODE_PATH` to a directory containing `@napi-rs/canvas` version 1.1.1. The harness defaults to `/private/tmp/motion-deps/node_modules`.

```sh
PYTHONPATH=. python3 benchmark.py > /tmp/control-replay.csv
diff -u trials.csv /tmp/control-replay.csv
```

Use `--dev` to replay the development seeds. The CSV uses `predict` for the calibrated policy.
