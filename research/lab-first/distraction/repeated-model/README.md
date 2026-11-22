# Can the editor just ask the model three more times?

**An extra person gave no clear ranking advantage over an extra model judgment.** Three people sometimes helped on 80 photos preselected for agreement when their earlier marks were withheld. The advantage shrank with a stronger image predictor. With the original marks available or on a broader sample, the practical gain is uncertain or negligible.

The proposed tap is “Tap one thing you’d remove” or “Keep as is.” The lab orders photos by the likelihood that another viewer, seeing the untouched photo, would mark a **fixed model-proposed spot** for cleanup. We show the 40 highest-ranked suggestions and score the fraction of independent viewers who painted that spot. [Fried et al.](https://www.ohadf.com/papers/FriedShechtmanGoldmanFinkelstein_CVPR2015.pdf) trained a distraction predictor with freehand marks. This ranking decision and the conversion of each largest painted region to a point are our reanalysis. Approval of a finished edit and visitor taps remain unobserved.

### What three extra judgments bought

On the 80 screened photos, withhold the early screeners' marks. Blend a learned predictor and a direct model estimate equally. The direct estimate starts with the proposing reader. The additional model judgments update it by averaging with three other forecasts. Human points update the learned predictor. The image specialist replaces the compact predictor in the second column. The comparison keeps the blending rule fixed.

| Inputs used to select 40 offers | Compact predictor | DINOv3 specialist |
|---|---:|---:|
| Starting blend | 44.51% | 46.04% |
| Add three model forecasts | 44.59% | 47.06% |
| Add three projected human points | 46.62% | 48.48% |
| Add both | 47.51% | 48.70% |
| People vs extra models, percentage points | +2.03 [−0.89, +6.18] | +1.41 [−1.51, +3.86] |
| People added after extra models | +2.93 [+0.08, +6.33] | +1.64 [−0.56, +4.26] |

With a **single** additional model forecast already available, one projected human point adds 0.97 points [−0.35, +2.23] in the specialist blend. With three forecasts, adding three people gains 1.64 points, equivalent to 0.66 additional matches across 40 offers for 240 reviews. Its interval includes a small loss. This is a per-batch illustration assuming one independent viewer per offer.

**The choice of comparator matters.** The standalone specialist using three human points gets 50.13%, versus 46.26% without them. With existing marks on these photos, the expanded specialist blend gets 51.70% before fresh points vs 51.06% after. On the 80 initially rejected photos it gets 18.19% vs 17.83%. Rejection used the same early panel that now supplies those outcomes. Use the [selection-independent replication](../unselected/) to judge wider applicability. Without a top-half quota, deciding whether to offer the edit or keep the image unchanged gained essentially zero from adding three people to the expanded specialist blend on screened photos.

### How to check

[Original inputs and protocol](../confirm/PLAN.md) · [Comparison plan](design.md) · [Compact results](results.json) · [Exploratory specialist blend](joint.json)

We used 256 disjoint source photos. On screened photos, hold out one of three worker panels from training and review, rotating the panel used for outcomes. On rejected photos use disjoint first-wave panels and train on later workers. Intervals use 1,000 paired draws, resampling photos and reweighting outcome workers. Re-rank the top half within each draw. They condition on source training, screening, 64 review draws and fixed model outputs. Several comparisons share items. These are exploratory estimates.

Three separate Codex contexts saw the same 160 unmarked photos, the proposer’s short description and exact coordinates. Each forecast the percentage of people who would paint the point and the percentage who would leave the photo alone. Photos shown four per sheet, both strata mixed, shuffled sheet order with seeds 94021 to 94023. All 480 judgments returned. Readers reported prior related image tasks, no definite repeats and no outcome access. Repeated contexts share model ancestry. People painted freely without seeing the proposal. Matching judgment counts offers no guarantee of the same cost or task. Original percentages are in reader1.csv through reader3.csv.

With NumPy, SciPy and scikit-learn installed, run from this directory.

```sh
python3 -B compare.py > /tmp/compact-repeat.json
python3 -B compare.py --specialist ../specialist > /tmp/joint-repeat.json
```

The original predictor and metrics are imported directly from the confirmation study. Specialist forecasts must match IDs and folds exactly. We checked that substituting three copies of the proposer reproduces the original points and baseline scores, and that the compact results reproduce after adding the specialist option. See the [specialist study](../specialist/) for the training split, frozen vision features, and standalone estimates.
