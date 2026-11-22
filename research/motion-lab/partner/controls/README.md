# Find Your Partner from pixels

The paired swap is invisible until the player moves. Across all 24 seed-by-level pairs, passive play gave byte-identical observed pixels under the two identities, and the correct side flipped. A single rightward probe and a pause sufficed on this sample. During the pause, select the wheel whose patch changed least from tick 24 to 48. This used absolute RGB differences and caught 48/48 boxes. On development seeds it caught 78/80. The distinction tests active information gathering in this simulator. The richer two-turn control had no measured advantage on the evaluation seeds.

| Control | Level 0, v0 | Level 0, v1 | Level 1, v0 | Level 1, v1 | Total |
|---|---:|---:|---:|---:|---:|
| Stay in the middle throughout | 0 | 0 | 0 | 0 | 0/48 |
| Stay still, then commit left | 7 | 5 | 7 | 5 | 24/48 |
| Probe and hold, match final absolute angle | 3 | 7 | 3 | 7 | 20/48 |
| Probe and hold, match turn direction | 10 | 10 | 10 | 10 | 40/48 |
| Probe and hold, match angular change | 12 | 12 | 12 | 12 | 48/48 |
| Probe and hold, pick smaller pixel change during pause | 12 | 12 | 12 | 12 | 48/48 |
| Right then left, match both angular changes | 12 | 12 | 12 | 12 | 48/48 |
| Tiny probe, pick smaller pixel change during first interval | 12 | 12 | 12 | 12 | 48/48 |

Each condition has 12 seeds. The same 12 seeds occur in all four columns. We froze the game and the bridge before evaluation. The player in partner.py receives screenshots and time. It compares positions estimated from the cream rims and gold wheel pointers inside rectangles localized on development screenshots. Ties choose left. At ticks 0, 24 and 48, a window contains the frames 8 ticks ago, 4 ticks ago and now, clamped at zero. These controls use the last snapshot in each window and can remember prior snapshots. Actions are held for 24 ticks. The typical probe first aims at x=0.65, 54 pixels to the right of the initial center. The two-probe version next aims at 0.35. At tick 48 the control commits to the nominal bay center at 96 or 264 pixels. Only the harness receives the seed, level, variant and final result. The probe design used the documented dynamics from [the game README](../README.md). No numerical headings enter the policy.

The pause strategy benefits from the decoy receiving a fresh destination at tick 24. The tiny probe at x=0.52 moves the glove 7.2 px while the decoy’s first movement is 31–65 px. This makes the smaller observed movement diagnostic by construction. The ordinary 54 px probe sits within the decoy range. A stronger comparison would give both robots trajectories matched for movement size and pauses. The contingency between player movement and wheel movement would then remain the informative feature. No human results were collected here.

## Reproduce

[All 384 trials](trials.csv) contain each command and final outcome. We checked the eight policies on seeds 1001–1020 before freezing the game, bridge and policies and evaluating 920001–920012. All 384 results and window hashes replayed exactly. The archive shares the [pixel harness and dependencies](../../controls/README.md) with the other motion controls. Run from this directory.

```sh
PYTHONPATH=. python3 partner.py > /tmp/partner-replay.csv
diff -u trials.csv /tmp/partner-replay.csv
```

The command also checks for identical passive pixels and opposite target sides on all 24 swaps. Use `--dev` for the development seeds. SHA-256 of the tested game is `69bf93242059e5b65deaff5f1d8a296b2310f919b5da9984986b3bdc735f7c81`.
