# Recovering the controls people rated

Every one of the 18,667 [Taperception](https://github.com/google-research-datasets/taperception/tree/0b225047b57a652ceea649355ae4b0758af58034) records joins to an original screenshot and element in [Rico](https://www.interactionmining.org/archive/rico). The released CSV gives a count of five raters who thought the highlighted element looked tappable. Its column `label` encodes the majority judgment (0 for tappable). Google and Berkeley selected elements using hierarchy flags and asked workers to discard misaligned boxes. Each person rated a median of 30 elements, up to 90. The release provides aggregate counts. Individual rater IDs, vote order, timings, and observed task outcomes are absent. Treating a random one of five votes as new feedback estimates prediction for another member of that panel under exchangeability. Generalization to first-time visitors remains open. [CHI 2022, §3](https://people.eecs.berkeley.edu/~bjoern/papers/schoop-tap-chi2022.pdf)

## What the hierarchy adds

| Original test split | Elements | Majority disagrees with flag | All five disagree |
|---|---:|---:|---:|
| Node marked clickable | 1,228 | 100 | 15 |
| Node marked nonclickable | 801 | 236 | 30 |
| Total | 2,029 | 336 (16.56%) | 45 |

The mismatch rate describes this selected sample. The `clickable` field is the node's recorded Android property. All nonclickable targets lack clickable ancestors, while seven test targets marked nonclickable contain clickable descendants. Of the clickable nodes in test, 29 are disabled. These properties leave successful activation at a specific coordinate unresolved. Restricting test to enabled elements with no clickable descendant, on activity packages absent from training and validation, leaves 317/1,892 majority disagreements (16.75%). A product team could prioritize controls for usability testing on that basis. Estimating improvement from a particular visual change requires testing variants.

## Reproduction

With Python 3.11+, Pillow, and curl, run `python3 prepare.py` here. It checks SHA-256 for the three public inputs, including Rico's 6.47 GB archive, extracts the 3,218 required screenshot/hierarchy pairs, rebuilds `manifest.jsonl` and writes `audit.json`. Allow about 8 GB of local storage. For existing extracted files, run `python3 join.py` followed by `python3 audit.py`. The four Python scripts are sufficient to rebuild from a clean directory.

The join indexes by screen ID and node `pointer` in `activity.root`. Train element `53010/e63f17b` occurs twice with identical node and parent chain, so it contributes once. Any unresolved or conflicting pointer fails the join. `bounds` is [left, top, right, bottom] in the 1440 × 2560 screen frame. Scale both axes to the JPEG dimensions, including on dialog overlays whose root has a nonzero origin. The manifest includes source columns, absolute image paths, image and frame dimensions, properties of the target/parent, and flags for clickable ancestors and descendants. Keep the two human-label columns out of automatic input features.

All 3,218 JPEGs decoded, all targets are visible per hierarchy and entirely within the coordinate frame. The images include 2,520 at 1080 × 1920 and 698 at 540 × 960. A visual spot check of 12 training targets across sizes and zero/nonzero root origins found plausible alignment. System dialogs recurred across apps. Copied visual templates remain possible.

| Split | Elements | Screens | Source packages |
|---|---:|---:|---:|
| Train | 14,781 | 2,567 | 1,845 |
| Validation | 1,857 | 309 | 224 |
| Test | 2,029 | 342 | 230 |

Source packages (`app`, from `ui_details.csv`) and screen IDs are disjoint across all splits. No test JPEG matches a training or validation JPEG by SHA-256. Some screens show an external application, such as the Android share dialog. For 91 test elements, the package of the displayed activity (`activity_package`) also occurs in train or validation. Excluding those leaves 1,938 targets on unseen activity packages.

## Evidence about changing a design

The CHI 2019 TapShoe paper describes a scenario with a fictional designer and reports feedback from seven professionals. The CHI 2022 follow-up reports exploratory designer feedback. A separate Google Material 3 Expressive experiment measured 33% faster first fixation and 20% faster task completion for 48 participants using ten apps. In an email prototype, the redesigned Send button was larger, recolored and repositioned above the keyboard. Participants located it four times faster. The link from a highlighted-element yes/no vote to choosing the better redesign is still untested in these sources. [TapShoe](https://amaswea.github.io/assets/tapshoe/AmandaSwearngin_YangLi_TapShoe_CHI2019.pdf), [Taperception](https://people.eecs.berkeley.edu/~bjoern/papers/schoop-tap-chi2022.pdf), [Google CHI 2026](https://research.google/pubs/usability-hasnt-peaked-exploring-how-expressive-design-overcomes-the-usability-plateau/), [Google Send study](https://design.google/library/expressive-material-design-google-research)
