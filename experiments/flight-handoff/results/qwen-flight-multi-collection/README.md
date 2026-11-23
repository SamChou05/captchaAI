# Flight replication across three independent demonstration collections

**On 375 fresh flight requests, students trained on whole sessions completed 20.80% exactly. Students trained on joined two-action relays completed 27.35%. The average relay-minus-whole difference was +6.55 percentage points.** Each of three new 48-request demonstration collections produced one whole/relay pair for each of the three training seeds. Every fitted student operated the entire native form alone from the blank state.

The paired 95% bootstrap interval across the 375 requests was **+5.4 to +7.7 points**, conditional on these nine fit pairs. A descriptive bootstrap that also resampled the three collections and the paired training seeds gave **−1.8 to +16.8 points**. Three training collections offer limited information about performance on future collections. The whole students recorded 702 exact completions and the relay students 923, each across 3,375 attempts on those same 375 requests. [Frozen protocol](../../multi-collection/design.md) · [Numeric report](summary.json)

**The fragments supplied useful training signal, and the size of the benefit depended on which data and training seed were used.** Collection B accounted for 170 of the 221 additional exact completions. One pair in B accounted for 106 of them, with the whole-trained student completing only 4/375 trips. On the larger evaluation of the original fixed students, one relay student lost 22.2 points relative to its matched whole student. A ten-point quality guarantee across fitted students failed on this task.

![Exact completion for the nine new fit pairs and simultaneous relay-minus-whole intervals for the three archived pairs](training-comparison.png)

## Freshly collected training data

Each table entry shows exact completions out of 375. Each pair uses the same fit seed and equal label counts for each demonstration request. The students were fresh rank-eight LoRA fits of the frozen 4-bit Qwen2.5-0.5B-Instruct model, updating 90,112 parameters per fit. Training used three epochs of next-action supervision over the 11 browser operations and supplied the reconstructed history in both arms.

| Collection | Fit seed | Whole | Joined relay | Relay minus whole (pp) |
|---|---:|---:|---:|---:|
| A | 7 | 113 | 110 | −0.8 |
| A | 17 | 109 | 100 | −2.4 |
| A | 27 | 92 | 83 | −2.4 |
| B | 7 | 4 | 110 | +28.3 |
| B | 17 | 52 | 114 | +16.5 |
| B | 27 | 115 | 117 | +0.5 |
| C | 7 | 60 | 58 | −0.5 |
| C | 17 | 58 | 110 | +13.9 |
| C | 27 | 99 | 121 | +5.9 |

The differences averaged **−1.9**, **+15.1** and **+6.4** points in collections A, B and C, respectively. The nine individual paired differences ranged from −2.4 to +28.3 points. Mean native reward was 0.732 for whole and 0.865 for relay, assigning −1 to unfinished attempts. The untrained base completed 0/375 on this panel. The original three fixed whole students averaged 22.2% on the same panel, and the original three relay students averaged 17.9%.

On the final screen, relay students more often had the requested passenger count and cabin, by 6.2 and 11.4 percentage points respectively. The whole collections supplied 36 retained passenger-decrement labels. Every one occurred when the displayed count was already below the target. Counting those labels as examples of how to correct an overshoot would misstate what the training data contained. [Passenger and cabin analysis](../../multi-collection/failure-analysis/README.md)

## Original frozen fits on 1,325 fresh requests

This larger comparison tested the six original adapters on the same 1,325 requests, including the 375 above. The prespecified one-sided test ruled out a loss of ten or more percentage points for **2 of the 3 pairs**. Each lower bound accounts conservatively for testing all three pairs. The final two columns use separate familywise two-sided 95% intervals to classify the direction of evidence. The ten-point allowance was illustrative. [Original 48-request training study](../qwen-flight/README.md) · [Archived adapter provenance](../qwen-flight/recovery/README.md)

| Seed | Whole exact | Relay exact | Difference (pp) | One-sided lower (pp) | Two-sided 95% interval (pp) | Two-sided decision |
|---:|---:|---:|---:|---:|---:|---|
| 7 | 189/1,325 | 198/1,325 | +0.7 | −2.8 | −3.2 to +4.6 | Within allowance |
| 17 | 541/1,325 | 247/1,325 | −22.2 | −26.9 | −27.3 to −16.9 | Loss exceeds allowance |
| 27 | 223/1,325 | 328/1,325 | +7.9 | +3.0 | +2.5 to +13.3 | Within allowance |

The base completed 0/1,325. Across all 16,025 student episodes there were 0 native 60-second expiries. Interface timeouts, invalid actions, incomplete submissions and wrong submitted itineraries all count against exact completion. [Per-policy and per-trip scores](scores.jsonl.gz)

## What the contributors produced

The same frozen Qwen3-4B teacher attempted each request in both arms. Whole sessions retained their action history. Relay contributors received the instruction, the current native form and zero or one prior action from their own fragment. Every recorded trajectory received a fresh-browser replay before deterministic, within-request action-count matching. Training retained usable actions from unsuccessful attempts.

| Collection | Whole exact replays / 48 | Relay exact replays / 48 | Matched labels per arm | Whole decisions | Relay decisions | Relay contexts |
|---|---:|---:|---:|---:|---:|---:|
| A | 45 | 46 | 315 | 348 | 318 | 173 |
| B | 46 | 47 | 299 | 330 | 301 | 164 |
| C | 44 | 44 | 311 | 337 | 315 | 172 |

Across 144 requests per arm, the whole collector used 1,015 decisions in 144 contexts and supplied 135 exact replays. The relay used 934 decisions in 509 contexts and supplied 137 exact replays. That is 7.52 versus 6.82 teacher decisions per exact replay. Teacher inference time prorated across concurrent cases totaled 389.9 seconds for whole sessions and 348.6 seconds for relays on this host. The three cohorts had 0 native teacher expiries. The 18 local student fits took 651.0 seconds in total. The report gives replay time and action-type counts for each collection. [Collection and fit metrics](summary.json)

The relay used 3.53 times as many contributor contexts. A human pilot would need to measure whether the shorter assignments compensate for the additional starts, reorientation and abandonment.

## Scope and verification

These results measure whether genuine two-action context resets preserve the training value of a trajectory on one constrained flight form. Each contributor sees a structured trip card and a visible form. Selecting a city or date runs a field-level browser operation that supplies the requested value. The original site grades the submitted itinerary. Both students trained on complete reconstructed histories, so this comparison estimates the effect of changing collection. A separate same-label ablation measured what happens when earlier fragments are removed from the training prompt. Human visitor completion rates and acquisition costs still require direct measurement. [Same-label history comparison](../qwen-flight-history/README.md) · [Native WGE flight task](https://github.com/stanfordnlp/wge/tree/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/html/flight/Alaska-auto)

An independent verifier recomputed exact completion from each recorded native grade and terminal reason, then reproduced both resampling intervals and the archived paired bounds. It checked the goal and recorded action history of every native evaluation, authenticated all 288 replay records, reconstructed all six matched training datasets and checked the six archived and 18 new adapter weights. The release can be audited with the Python standard library. [Independent verifier](../../multi-collection/verify.py) · [Reproduction instructions](../../multi-collection/README.md)
