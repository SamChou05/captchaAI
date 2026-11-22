# Find Your Partner, paused reader

One Codex observer caught the correct parcel in **48/48 coupled episodes and 25/48 detached episodes**. The paired difference was +47.9 percentage points [22.9, 75.0], with 23 coupled-only successes and zero detached-only successes. The interval resamples the 12 seeds as clusters (20,000 draws, NumPy seed 188), conditional on this reader. Success in both identity swaps occurred in 24/24 coupled seed–level pairs and 12/24 detached pairs.

| Response speed | Partner identity variant | Coupled | Detached |
|---|---|---:|---:|
| Fast | 0 | 12/12 | 7/12 |
| Fast | 1 | 12/12 | 6/12 |
| Slow | 0 | 12/12 | 6/12 |
| Slow | 1 | 12/12 | 6/12 |

**Magnitude explains how the game could be solved.** The reader used the same probes everywhere, x = 0.95 then 0.10. The lane clamped these to a sweep from x = 248 to 112 pixels. In the final observation (ticks 40–48) the coupled wheel turned farther than the decoy in all 48 cases, by at least 20.56°. In detached episodes the reader chose the farther-turning wheel in 43/48 cases. This post-hoc check used internal angles after all actions were locked. A follow-up could match the wheels' angular travel and test whether the observer recognizes the signed relationship with the glove. Human performance and real-time latency remain open.

**Protocol.** Each seed 920001–920012 appeared at two speeds, with both partner sides and both coupling modes. One randomized order mixed all 96 episodes, with stable opaque codes across stages. The reader inspected 360 × 240 frames at [0], [16,20,24] and [40,44,48], submitting all 96 commands for each stage before advancing. Each command lasted 24 ticks. The player instruction was fixed throughout. “Slide to turn your wheel. Find the robot whose wheel turns with yours, then catch its box.” The last command was either 0.25 or 0.75. The detached partner followed `independentTrace("view-control-763:" + seed)`. Within each coupled–detached pair, the initial scene, decoy, first two commands and their timing matched. All 672 frames were reconstructed pixel-for-pixel. Stationary frames at ticks 0, 24 and 48 matched across all eight conditions of each seed. [Game and controls](../README.md)

The fresh subagent reported seeing the broad design and seed range through inherited user messages. Episode assignments, source, internal states and outcomes stayed hidden. It could inspect earlier sheets and compare repeated scenes within one context. The result measures use of feedback after fixed probes. The advantage of adaptive probe selection remains unmeasured.

[responses.csv](responses.csv) records all 288 commands and engine outcomes. Run `node check.cjs` to replay the frozen actions and recompute success and angular-travel diagnostics. Game SHA-256 at collection was `69bf93242059e5b65deaff5f1d8a296b2310f919b5da9984986b3bdc735f7c81`.

