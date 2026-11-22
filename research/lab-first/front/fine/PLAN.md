# Fine-angle front selection

Frozen before inspecting pair decisions. The 122 household objects in the shared, quality-screened packet are the units. The primary reference is the curated Objaverse-OA front along +X in aligned glTF space. The second is the accepted CanoVerse pose transferred by mesh registration. Compare raw +Z and a quarter-turn category correction using the plurality of other objects in that category. Estimate the correction via the full transformed axes if available. Mark unstable correction and large disagreement explicitly. Initial 151 shared objects were filtered upstream before automated evaluation.

## Controlled separation

Render a ring of 36 views per object, step 10°, phase uniform by a fixed hash. Use a canonical-independent ring index, orthographic projection and elevation 10°. The source box sets framing at a conservative scale across the whole ring. Pair the nearest ring view to the OA front with each of its ±10°, ±30° and ±90° neighbors separately. Permute answer order reproducibly and balance keys per separation. Each pair is a single isolated trial. The nearest image is within 5° and either side can contain the better image. Exposing multiple trials for the same object can reveal the recurring view. A participant would receive one trial per object.

The single-picture baselines measure foreground-mask reflection, grayscale reflection and long horizontal line evidence. Orient Anything V2 predicts independent azimuth probabilities at its published 518 px resolution. Compare front probability within ±5°, likelihood of the pair given the unsigned separation with unknown phase in ±5° and sign, and a majority of the pair specialist, silhouette and horizontal line rules. All use only candidate pixels and the study design. They receive no candidate indices in a shared ring. No learned weighting or threshold tuning. Randomize exact score ties by taking the first displayed image.

The extra-view study gives the model four views at indices 0, 9, 18 and 27 in the random-phase ring and knows relative yaw steps. Infer absolute front by pooling the azimuth distributions in the shared frame. Pin the mapping using an independent convention check, or infer the sign from the same four distributions. A second control estimates the bilateral axis from reflection error across all 36 renders. Compare ring evidence with the semantic estimate. These tools model an asset-owning lab.

## Natural proposal test

Use the semantic estimate from the four context views to propose a direction. Propose the most bilaterally symmetric direction within 45° of it from the full ring. Quantize both to rendered views. Report how often there is any choice, the gaps, angular error of always selecting each proposal, and the best available error. Evaluate same-screen selectors on distinct proposals if their logits are available. No reference label is used to propose either. This is a horizontal-only analogue of the semantic and geometric proposals in CanoVerse. Its authors show a reference template and use five proposals including vertical and inverted hypotheses.

## Analysis

Report reference choice and angular error with paired signs kept together in object bootstrap intervals. Describe source agreement over pairs and the remaining ambiguous cases under the predeclared majority. On pairs with agreement from both curation pipelines, report automated performance. Include a ≤10° acceptance analysis because the original paper regards errors of that size as permissible. There are zero first-time human trials in this study. These are image-to-curated-reference comparisons. No outcome establishes a human advantage or visitor time. Inference is on the fixed local packet.
