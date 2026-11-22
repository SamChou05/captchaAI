# Can one path choice teach a better cord tracer?

The starting and ending positions of a cord section are given. Several routes reach those endpoints. Some follow the cord throughout, and others skip a loop, switch strands or retrace part of the route. A single tap could choose a complete annotation from a set of machine-generated paths. The selected path would give a robotics team a candidate centerline for training a tracer. This experiment uses previously hand-traced real cord images to approximate what a single expert choice might provide. [HANDLOOM paper](https://proceedings.mlr.press/v229/viswanath23a.html) · [Original code and data](https://github.com/vainaviv/handloom/tree/4b23ef54ccb85d814965f8ae1c22e91f3e5171ed)

## Design fixed before scoring

The released test set includes 75 annotations that also appear in the specialist’s training data. Use these 75 as the selector's training pool, and evaluate on the other 35, spanning 29 photos absent from specialist training. The split is by source photograph. Use the supplied specialist checkpoint to trace forward and backward from two short, 24-pixel stubs at the marked ends. Join its traces and select four or fewer geometrically diverse candidate routes using only the predicted paths. Every candidate starts and ends at exactly the same two points. The known endpoints supply no information for ranking these candidates. A public route from a human annotator supplies the missing interior.

Compare the default specialist splice, shortest route, least retracing, and smoothest route with a learned ranker. Derive one idealized expert choice per chain by selecting the candidate with highest ordered agreement against the full hand trace. Separately approximate a point label by selecting the candidate that best matches the hand trace’s midpoint in its central region. Compare with labels from a blinded Codex chat that reviews the same alternatives. It sees the same photo in each panel, with a colored trace running from a green mark to a red mark. The actual user action of reviewing candidate paths is unmeasured. Producing a dense manual trace requires more work than one tap.

Fit a ridge ranker with penalty 10 on standardized, within-chain centered geometric features of the candidate routes. Binary-choice targets are 1 for the selected candidate and 0 for the others, splitting ties. A separate arm uses a continuous quality score from the full hand annotation. Evaluate on the fresh chains with **zero test-time human labels**. The primary outcome is the fraction of sampled points within 12 pixels of the reference at corresponding normalized arc lengths on the outer 10–30% and 70–90% of each route. The secondary outcome is a symmetric F1 for points within eight pixels, ignoring order. Average within photographs, then across photos. Bootstrap whole photographs while holding training fixed. A separate fresh blinded Codex context selects routes directly on the test cases with multiple proposals. Compare that with the learned ranker and the best available route in hindsight.

## Findings

**Selecting among complete routes worked best when a visual model reviewed the proposals directly.** Across 29 evaluation photos, Codex raised the ordered-point score from **57.02% to 81.50%**, a gain of 24.47 percentage points with a 95% photo bootstrap interval of [11.58, 38.77]. The best available choice on each span in hindsight yielded 86.02%. Selection improved how faithfully the tracer followed the cord in sequence. The order-independent F1 rose from 93.78% to 96.74%.

| Selection rule | Ordered points within 12 px | Order-independent F1 |
| --- | ---: | ---: |
| Default specialist splice | 57.02% | 93.78% |
| Geometry ranker trained on reference-derived choices | 60.20% | 95.09% |
| Same ranker trained on Codex choices | 63.52% | 95.93% |
| Direct Codex choice on each evaluation image | 81.50% | 96.74% |
| Best ordered score available per span | 86.02% | 96.38% |

Training with the idealized expert choices gained **3.17 points [−0.82, 10.34]** over the specialist and **−3.32 [−8.37, 0.00]** relative to training with model choices. Six training spans and two evaluation spans had a single proposal. Of the remaining 102 displays, Codex chose a path for each of 69 training spans and a separate blinded context chose for 33 evaluation spans. The exact checkpoint identifier was unrecorded. The learned ranker sees nine geometric features. The direct observer also sees the photograph. Reference-derived choices optimize agreement with the entire trace, while our evaluation emphasizes the outer portions. A richer visual student could learn differently.

**Set this aside as a source of uniquely useful human choices.** Research value comes from distinguishing routes through crossings. Selecting a panel would label an entire proposed route in one tap. The demonstrated headroom above the direct visual observer is 4.52 points [0.00, 12.43]. Actual one-tap human accuracy, speed and effect on robot manipulation remain open. All choices already satisfy the endpoint condition, so reaching both ends supplies no independent check. The original specialist training code monitors test loss for checkpoint selection. The evaluation split certifies image separation only. [Split audit and reproduction](README.md)

## Reproduce

Run `python3 -B research/cord-routing/selector.py` with NumPy and SciPy. This scores the archived traces and blinded choices offline. The order field in `choice-labels.csv` gives the zero-based proposal indices as displayed in panels A–D. Keep leading zeroes. To render the shuffled displays with Pillow, run `python3 -B research/cord-routing/selector_packet.py /path/to/pinned/handloom /path/to/new/folder`. Rebuilding from the pinned source reproduced all 102 PNG files and the presentation key byte for byte. Each saved choice matches the original response and its displayed ordering. The longest-route heuristic and the interval for direct Codex versus default were added after inspecting the primary scores.
