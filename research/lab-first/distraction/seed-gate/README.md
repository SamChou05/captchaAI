# Grading a one-tap cleanup choice leaves little extra information

**Drop photo cleanup as a stand-alone CAPTCHA.** With three earlier responses as a key, a tight check accepted **57.0%** of inferred human taps, **67.5%** of an independent vision model’s choices, and **61.3%** of “Keep as is” every time. Even giving every person the best possible position for their chosen response type would accept just **87.1%**. People disagree on whether to leave the photo alone.

### A correct answer is hard to define

Use the same 80 screened photos on which extra reviews helped prioritize suggested edits. Convert each earlier or later freehand submission into a point in its largest marked region, interpreting blank as “Keep.” [The original study](https://www.ohadf.com/papers/FriedShechtmanGoldmanFinkelstein_CVPR2015.pdf) allowed multiple areas, toning down a distraction, and skipping. People never saw our one-tap wording. The 1,727 later records come from 230 distinct workers. Only 39 are the worker’s first photo in their first recorded assignment. Median time for those full brush submissions was 44 seconds. Visitor tap time, uncertainty, abandonment and explicit keeps remain open.

Accept a point close to any of three earlier points. Accept Keep if any earlier response was blank. Distance is Euclidean after normalizing width and height separately. A 0.15 radius allows 15% of the width horizontally or 15% of the height vertically. Draw 64 keys per photo without replacement within each key. Weight photos equally, then draws and people. These are **offline agreement rates**, conditional on the published photos and our conversion assumptions.

| Acceptance rule with three seeds | Human proxy | Original proposing model | Independent Codex | Qwen | Always Keep |
|---|---:|---:|---:|---:|---:|
| Tight, 0.15 | 57.0% | 58.2% | 67.5% | 44.0% | 61.3% |
| Wider, 0.35 | 69.3% | 77.2% | 78.7% | 70.8% | 61.3% |
| Any point if a seed pointed | 87.1% | 96.3% | 90.5% | 97.5% | 61.3% |
| Tight, only keys the original model missed | 46.6% | 0% by selection | 39.6% | 26.7% | 65.7% |

Human minus fresh Codex on tight keys was −10.6 percentage points [−17.6, −4.0]. The last row shows why selecting model misses can mislead. Always Keep beats people by 19.2 points [10.5, 28.0] on those same keys. Among nonblank human submissions, 51.6% pass the tight key. Among the 39 first-photo submissions the photo-weighted pass estimate is 39.5%. With just one seed the overall tight human pass rate falls to 27.9%.

The independent Codex session saw unmarked photos with percentage ticks and the preview wording “Tap one thing you’d remove. Like the photo as it is? Choose ‘Keep as is.’” It could also decline or skip. It saw no proposals, keys or outcomes and reported no known prior exposure. It pointed on 55 and kept 25. The original proposing model keeps at zero confidence and otherwise points. [Qwen’s native-format pass](QWEN.md) has full coverage. A first CSV protocol failed to parse on 58 of 80 photos. We used a fixed native format for a fresh run of the entire batch without grading feedback. The format strongly affected Keep choices. Different response workflows and unverified training exposure limit comparisons. No real protected websites or access denials were involved.

### What reaches the lab

Rank the 40 of 80 model-suggested removals that independent viewers would most often paint. Start with the compact model, the proposing model’s forecast and the three seeds. Hold the blend and training protocol fixed. After one visitor attempt per photo, compare the information available to the grader against the additional information in a passing point.

| Information available, tight three-seed key | Viewer support on 40 offers |
|---|---:|
| Existing seeds and models | 47.72% |
| Also learn whether the attempt passes | 47.68% |
| Approximate accepted response using the seeds and pass flag | 47.82% |
| Use actual passing response details | 48.20% |
| Use all responses, including rejected points | 48.44% |

The extra detail beyond reconstructing it from the key gave **+0.38 points [−0.11, +0.97]** with one attempt, **+0.76 [−0.11, +1.42]** with three. Releasing the detail only where the original proposer failed gave **+0.07 [−0.19, +0.27]** versus pass flags with one attempt and **+0.05 [−0.41, +0.39]** with three. This last comparison measures impact on the whole batch. Each condition charges for attempts, including failures. Three seeds and one arrival on 80 photos cost 240 seed responses plus 80 attempts, on top of qualifying the batch. In this archive qualification and seed panels overlap. Buying all those taps anew is hypothetical.

In an exploratory direct comparison, including all three attempts’ details instead of passing details raised support by 0.74 points [−0.08, +1.19]. Disagreement may itself help the lab model a different viewer. It would be a poor basis for denying someone access. The learned decision here is batch ranking, with no claim of better finished edits, a better generator or a successful verification system.

### Reproduce

[Plan](design.md) · [All radii, budgets, controls and intervals](results.json) · [Raw fresh reader choices](answers.csv) · [Independent model comparison without a gate](../repeated-model/README.md)

Run `python3 -B study.py` here with NumPy, SciPy and scikit-learn. The 256 source photos and 80 test photos are disjoint. Rotate three later panels, holding the evaluation workers out of training and arrival roles. Early workers supply the key. Keep the original frozen ridge and 50:50 blend. The key-based control replaces each passing answer’s features with the mean of seed features. Primary intervals use 1,000 paired draws resampling test photos and reweighting outcome workers, with fixed source, donor and key draws. Pass-rate intervals reweight the later respondents and photos. Intervals exclude retraining, screen selection and alternative ways of converting masks to taps. The 5,120 draws reuse 80 photographs. We verified 5,181 vectorized grades against scalar computations, and rank outputs independently of the blind reader files. All claims apply only to this protocol.
