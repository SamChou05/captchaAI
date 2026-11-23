# Relay students more often finished with the requested passengers and cabin

Across nine matched student fits on the same 375 new trips, **30.0% of relay runs versus 22.8% of whole-session runs had both controls right at the end**. Passenger count was the harder control in both arms. The size of the joint advantage differed across training collections. It was −1.3 points in corpus A, +16.7 in B and +6.2 in C. [Per-fit counts and paired estimates](summary.json)

| Terminal screen, including non-submits | Whole / 3,375 | Relay / 3,375 | Relay minus whole, percentage points (95% paired interval) |
|---|---:|---:|---:|
| Passenger count correct | 919 (27.2%) | 1,128 (33.4%) | +6.2 (+4.6 to +7.9) |
| Cabin correct | 2,706 (80.2%) | 3,091 (91.6%) | +11.4 (+10.0 to +12.9) |
| Both correct | 769 (22.8%) | 1,012 (30.0%) | +7.2 (+6.0 to +8.4) |

Whole-session students overshot the passenger count **1,483 times** and undershot it 973 times. Relay students overshot **1,128 times** and undershot 1,119 times. When first class was requested, 609 whole-session runs and 275 relay runs ended in coach. When coach was requested, 60 whole-session and nine relay runs ended in first class. Every final or last-known screen exposed both fields. [Requested and observed values](summary.json)

Whole-session students submitted 3,170 times and achieved **702 native perfect scores**. Relay students submitted 3,373 times and achieved **923 native perfect scores**. All perfect scores agreed with both visible controls. Another 63 whole-session and 89 relay submissions had the right passengers and cabin while receiving a lower native grade. Among the 205 whole-session non-submits, 189 exhausted their action budget and 16 stopped after repeated no-ops. The two relay non-submits timed out during a UI action, so the analysis uses the last screen observed before that attempted action. Native episode deadline expiries numbered zero in both arms. [Native grades and termination reasons](summary.json)

## What the training examples contained

Across the three collections, the whole-session teacher proposed 44 decrements and retained 36. The relay teacher proposed zero. Each retained decrement came from a different training request. **All 36 were chosen when the displayed count was already below the requested count.** Neither arm supplied a retained demonstration of reducing an excessive passenger count. All retained increment actions in both arms were chosen below the target. [Training counts and pre-action state](summary.json)

| Corpus | Whole increment / decrement labels | Relay increment / decrement labels | Labels per arm |
|---|---:|---:|---:|
| A | 52 / 16 | 52 / 0 | 315 |
| B | 36 / 7 | 36 / 0 | 299 |
| C | 51 / 13 | 47 / 0 | 311 |

For a publisher, an action count alone is a poor measure of recovery coverage. Keeping the requested state, the state before and after each action, and whether the move reduced the discrepancy lets a buyer distinguish a recovery demonstration from an attempted action in the wrong direction. The comparison changed multiple training labels together, leaving their individual effects unresolved.

## Reproduce

The evaluation unit is a unique request. Each of the 375 requests was seen by nine paired fits, trained on three independent corpora with three seeds each. The secondary percentile intervals resample the 375 shared requests 10,000 times, keeping the 18 outcomes for that request together. They condition on the observed collections and fits. Cabins use the browser adapter’s visible first-class flag, with the collapsed default interpreted as coach. The native perfect grade requires an executed submit, an unexpired episode and raw reward exactly one. Matching two visible controls can still leave other native fields wrong. [Frozen secondary protocol](design.md) · [Main replication](../README.md)

From the repository root, use the completed local replication archive. The analysis verifies the original native scores and goal hashes, then cross-checks retained labels against the frozen collection receipts.

~~~sh
python3 -m unittest discover -s experiments/flight-handoff/multi-collection/failure-analysis -p 'test_passengers.py'
python3 experiments/flight-handoff/multi-collection/failure-analysis/passengers.py \
  experiments/flight-handoff/.local/multi-collection-20303fd71b27b466 \
  /tmp/flight-passenger-analysis.json
cmp /tmp/flight-passenger-analysis.json experiments/flight-handoff/multi-collection/failure-analysis/summary.json
~~~
