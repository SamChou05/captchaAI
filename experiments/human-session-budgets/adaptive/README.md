# Can an adaptive handoff fit a five-second visit?

With two seconds allowed for a new visitor to orient, **the adaptive rule fit every operation in 62 of 119 fresh multistep recordings (52.1%). A checkpoint every two operations fit 47 (39.5%).** Seventeen recordings fit only under the adaptive rule and two only under the fixed-two rule. Giving each named task equal weight, the paired difference was +13.4 percentage points (95% hierarchical bootstrap interval +4.9 to +23.7). The original human performed each trace alone. Visitor handoffs and the two-second cost are modeled. [Study design](design.md) · [Results](results.json)

| Checkpoint policy | Complete traces fitting | Mean handoffs on that policy’s fitting traces |
|---|---:|---:|
| After one operation | 62/119 | 2.85 |
| After two operations | 47/119 | 0.83 |
| After three operations | 44/119 | 0.34 |
| Adaptive, using elapsed time and historical durations | 62/119 | 0.98 |
| Best feasible cuts with all future timings known | 66/119 | 0.80 |

**The advantage over one-operation visits was fewer handoffs.** On the 58 traces that both policies fit, the adaptive rule used 1.53 fewer handoffs on average. Each method fit four traces the other missed. The first visitor gets the full five seconds. With two seconds spent on orientation, later visitors get three seconds to act. Letting an early operation stay with the first visitor can therefore make a trace feasible even when transferring after every single operation would fail. The adaptive rule used 0.32 more handoffs than the hindsight minimum on the same 62 successful traces. [Matched comparisons](results.json)

**Coverage on work that actually exceeds five seconds was much lower.** Of 91 such attempts in the fresh sample, 22 fit with the adaptive rule, 25 with fixed one, eight with fixed two, and 26 with the best hindsight partition. Most exceeded the cap somewhere even with perfect knowledge of when to hand off. In the subset with at least six operations, the adaptive rule fit seven of 23, compared with five for fixed two and 11 for both fixed one and hindsight. These counts limit what checkpoint scheduling alone can achieve on this workload. [Subgroup results](results.json)

| Assumed orientation per later visit | Fixed one | Fixed two | Fixed three | Adaptive | Best possible |
|---:|---:|---:|---:|---:|---:|
| 0 seconds | 91 | 61 | 52 | 72 | 91 |
| 1 second | 81 | 57 | 49 | 68 | 81 |
| **2 seconds** | **62** | **47** | **44** | **62** | **66** |
| 3 seconds | 41 | 44 | 42 | 53 | 54 |
| 4 seconds | 13 | 35 | 37 | 36 | 42 |

All entries use the same 119 recordings from 18 task types. The adaptive rule continued when the remaining visit time could cover the estimated 75th percentile of the next operation’s duration. The estimate used past recordings from other task families and grouped them by the number of operations already completed and whether the last one took at least one second. Both features are available at decision time. Every policy had to preserve all work. The hindsight comparison minimizes visits given the actual future durations. [Implementation](adaptive.py) · [Tests](test_adaptive.py)

The second sample uses 190 new Mechanical Turk assignment IDs drawn from 22 public MiniWoB++ task types. The first study’s 491 assignment IDs were excluded before selecting this sample. Two fresh recordings had no initial state and one had no countable action; 187 were usable. In the primary subset, 106 of 119 attempts received full reward. Global worker identities are unavailable. The fit interval resamples named tasks and then recordings, conditional on the estimated rule. It cannot establish the time an unfamiliar person would actually need to orient or the effect of breaking their train of thought. [Source archive](https://github.com/stanfordnlp/miniwob-plusplus-demos/tree/6506e1a444f32af99c487bd59be5b925476d9108) · [Sample lock](sample-lock.json)

Timing starts at the original browser episode clock and ends at its last recorded event. An intermediate transfer can happen only after a native click or navigation-key release is observed in the browser’s bubbling phase. Typing runs, scrolling, pauses, and incomplete presses stay with the visitor until an eligible checkpoint. This stricter requirement and the new recordings account for differences in absolute coverage from the first study. Published outputs contain aggregate results. [Original two-action study](../README.md) · [Browser recorder](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/html/core/record.js)

## Reproduce

From this directory, run the following with Python 3. The analysis verifies cached public files against their pinned Git blob IDs and downloads missing ones into ignored storage.

```sh
python3 adaptive.py lock
python3 -m unittest discover
python3 adaptive.py analyze
```
