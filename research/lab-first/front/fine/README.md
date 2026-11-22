# Which view faces you?

Drop the fine-angle pair as a verification game. At a separation of just 10°, a line detector chooses the image closer to the curated front on **233/244** trials. A specialist combined with geometry reaches **234/244**, including **177/181** when both curation projects agree. With the same models proposing the choices for a lab, perfect pair review could bring only **one more of 122 objects** within 10° of the curated front. A separate Qwen3.5-9B check catches all five recoverable front/back reversals when offered the opposite side and introduces one new reversal. Its combined selector gets **114/122** within 10°, with **116/122** attainable from the candidates.

## Choosing between two views

Each of 122 quality-screened household meshes has 36 views at 10° increments, starting at a different, hash-randomized angle. In each trial the closest view to the Objaverse-OA front, within 5°, competes with a neighbor to its left or right. Both signs are separate trials, giving 244 per separation. The better option appears first exactly half the time. Model and rule decisions are independent across trials. The images use orthographic projection, 10° elevation, fixed lighting and a white background. Answer order, variant signs and starting angles are separate variables. Categories, keys and ring positions are hidden from the direct selectors.

| Agreement with OA, out of 244 | 10° apart | 30° apart | 90° apart |
|---|---:|---:|---:|
| Foreground outline symmetry | 222 | 219 | 217 |
| Grayscale symmetry | 229 | 237 | 196 |
| Long horizontal lines | 233 | 240 | 132 |
| Orient Anything V2, probability near front | 177 | 237 | 242 |
| V2, predicted angle closest to front | 202 | 227 | 227 |
| V2, pair likelihood | 183 | 241 | 241 |
| **Majority of outline, lines and pair likelihood** | **234** | **244** | **228** |
| Extra access to four evenly spaced views, V2 | 197 | 223 | 228 |
| Extra access to 36 views, bilateral symmetry | 233 | 240 | 223 |
| Second curation, nominal CanoVerse axis | 171 | 201 | 204 |
| Second curation, category convention estimated on other objects | 181 | 214 | 219 |

On all 244 close pairs the line rule took a median **6.8 ms** per decision (95th percentile 11.0 ms) including both local PNG decodes, grayscale conversion and scoring in a single-threaded OpenCV 5 pass on the M5 Max.

At 10° the majority matches OA on 95.9% of trials, with a 95% object-bootstrap interval of 93.0–98.4%. Its mean angular error is 2.42°, compared with the nearest available view at 2.21°. Eight of its ten misses fall within 10° of OA. Only four of the ten coincide with agreement between the curation projects. Just one miss combines agreement and an error over 10°, at 10.5°. On half the trials both views fall within 10°. The paper treats this amount of error as permissible in its own pose study. Our 10° threshold is a sensitivity check on yaw. [CanoVerse, Table 5](https://arxiv.org/html/2603.07144v1#S4.T5)

## A lab generating proposals without access to the answer

The first proposal maximizes V2's joint azimuth likelihood over four equally spaced context views in the random-phase ring. The second picks the most bilaterally symmetric view within 45° of the estimated direction using all 36 silhouettes. Proposals are snapped to the ring. The two choices use only the asset and its renders. This approximates the horizontal semantic and geometric suggestions in CanoVerse, whose annotators also see a category template and proposals for the inverted side and vertical alignment. [CanoVerse, Sections 3.1–3.2](https://arxiv.org/html/2603.07144v1#S3)

The suggestions coincide on **74/122** objects. Of the remaining 48, 30 pairs differ by 10°. Choosing geometry every time matches the OA-closer view on 34/48, the line rule on 40/48 and the majority on 40/48 (95% interval 72.9–93.8%). For these pairs the majority uses V2's front probability because the proposals have no prescribed separation. The curations agree on 33/48, and the majority gets 30 of those 33. Of the eight majority misses, three have support from both curations. None of those three could move from outside to inside 10° through better pair selection. The one recoverable object, F103, has different preferences across the two references.

| Selector across all 122 objects | Within 10° of OA | Mean yaw error |
|---|---:|---:|
| Semantic proposal | 99 | 14.93° |
| Geometric proposal | 107 | 14.53° |
| Pair majority | 110 | 13.02° |
| Perfect pair selection using OA | 111 | 12.04° |
| V2 selecting from the pair and opposite side | 106 | 13.95° |
| V2 chooses side, then pair majority refines | 109 | 13.30° |
| Qwen chooses side, then pair majority refines | 114 | 6.10° |
| Calibrated CanoVerse adjudicates the seven Qwen disagreements | 115 | 4.64° |
| Calibrated CanoVerse selects from the three | 103 | 21.21° |
| Perfect selection using OA with the opposite side available | 116 | 4.28° |

In the exploratory third-proposal test, the third view is 180° opposite the geometric suggestion. Duplicate views collapse, giving 74 two-option and 48 three-option screens. Adding this view makes five additional objects recoverable within 10°. Both curations support the opposite side on each of them, covering two televisions, two bookcases and a microwave. The oracle improvement in mean error comes primarily from large direction mistakes. Attaining it requires recognizing the correct side. The two-stage automatic selector chooses the opposite side when its V2 front probability exceeds both near proposals. Otherwise it uses the original pair vote. The calibrated CanoVerse proxy uses another accepted pose to select a candidate. Its failures can reflect conventions or differences in curation. This is a test of selection from rendered outputs. Fresh human accuracy and downstream training gains remain open.

I added an independent Qwen3.5-9B check after observing the wrong-side errors. Qwen saw the geometric suggestion and its opposite side by side in both orders on every object. I averaged its first-token A/B log odds across orders. When it preferred the initial side, the pair vote refined the angle. It preferred the opposite side on seven objects, correcting all five recoverable reversals and introducing one in F119. On F026 its switch improved the angle but left error above 10°. This selector matches the nearest available option on **116/122** (95% interval 91.0–98.4%), including **103/105** where the curation projects agree. Its 114 choices within 10° leave two possible further gains by that criterion. For one of them both curations support the better option. Using the calibrated CanoVerse side choice to adjudicate only the seven disagreements brings the total to 115/122. This describes the potential value of reviewing a small disagreement queue. Qwen was added after examining the same items, and its saved four-view choices for those five objects were checked before the two-view run. Generalization and independent first-time judgments need fresh testing. [Qwen snapshot](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

For the 13 distinct natural pairs where two automated cues disagree (the line rule and V2's modal angle), the majority picks the OA-closer option on 9/13 and the calibrated CanoVerse proxy on 8/13. Replacing the majority with the proxy increases mean error by 1.05° on those pairs (95% interval for the reduction −3.08° to +0.41°). A human label could resolve which side people perceive as the functional front. Establishing added value requires independent votes on those same items and a held-out lab decision.

## Sensitivity and limits

- **Camera elevation.** At eye level and 10° separation, the line rule falls to 151/244. Grayscale symmetry still reaches 219/244 and the whole-ring silhouette rule 232/244. At the initial elevation, oblique views tilt horizontal object edges. Orthographic eye-level views preserve their horizontality. The eye-level test covers geometry.
- **Source alignment.** OA starts from a VLM choice among four cardinal renders followed by manual checking and Blender refinement. In all 122 registered meshes the OA front coincides within 0.01° with a signed original coordinate axis. The manufactured household objects and authored axes favor geometric cues. A second curated rotation from CanoVerse gives a separate reference with its own category template. After assigning each object's template axis by plurality among other objects in its category, 89/122 projected headings are within 5° of OA and 101/122 within 10°. Category correction uses OA on those other objects. Restricting to aligned headings within 5°, up axes within 10° and registration error below 1% of the mesh diagonal, the main majority gets 157/160 at 10°. We evaluate yaw after registration into the OA mesh frame. Pitch and roll are fixed for the images. [Objaverse-OA, data processing](https://arxiv.org/html/2506.08640v1#A1), [CanoVerse](https://arxiv.org/html/2603.07144v1#S3)
- **Centering on the other curation.** Forming pairs around the calibrated CanoVerse direction, the majority of outline, grayscale and line rules selects the CanoVerse-closer view on 200/244 trials at 10°, including 175/181 where OA agrees. At 30° the line rule gets 238/244. A discrepancy between curations can make an automated choice score as a failure under one reference.
- **Pretraining.** The adjacent specialist audit found 26 shared asset IDs in the V1 training list. Excluding these leaves the main majority at 184/192 for 10° and 192/192 for 30°. Other forms of exposure remain unresolved. The line and reflection rules use fixed image measurements. [V2 project](https://orient-anythingv2.github.io/), [V1 render inventory](https://huggingface.co/datasets/Viglong/Objaverse_render_random/tree/cc2cf2cb38ca869184976392115eb0196a603877/final_ans)
- **People.** These 122 objects have accepted poses from two curation pipelines. The original screens, repeated individual choices, first-attempt times, enjoyment, uncertainty and skips on our pairs are unavailable. CanoVerse reports ten initially inexperienced annotators after standardized training. Its low-proficiency group averaged 4.0 seconds and 6.7° error, and its high-proficiency group 2.6 seconds and 5.9° on its own DREDS protocol. A consented first-time study would give each person one trial per object, include unsure and skip, and test agreement and response times specifically on wrong-side cases with independent adjudication. [CanoVerse, Table 5 and protocol](https://arxiv.org/html/2603.07144v1#S4.T5)

## Reproduction

Run `python analyze.py` and `python sensitivity.py` here with NumPy and SciPy. They reproduce the JSON aggregate results from `measurements.npz`, `level.npz`, `side.jsonl` and the 26 IDs in `predecessor_overlap.json`. The function `observations` reconstructs each shuffled trial, keys, view indices and predictions. Intervals resample whole objects 5,000 times with seed 982. They describe this screened set and its correlated trials. [Pre-analysis design](PLAN.md), [primary results](results.json), [sensitivity results](sensitivity.json)

The initial plan specified a V2 likelihood with known unsigned gap. Its results were 123, 243 and 242 correct. The reported primary majority marginalizes the possible gaps (10°, 30°, 90°) equally so each selector receives the same visible pair. This decision preceded inspecting the outcomes. The modal-angle score, geometry-only vote, eye-level and cross-source repeats, predecessor exclusion, review subset, third proposal and Qwen side check are exploratory. Full-ring and context controls use relative view geometry. The four-view model pools independent predictions by maximizing the summed log probabilities over phase and direction of rotation. The whole-ring silhouette rule compares every view with the reflected view opposite it about a candidate axis. The line rule weights near-horizontal segments longer than 15 pixels by squared length and a 1° Gaussian. Images and labels are shared across all direct baselines.

For fresh inference, run the following in an empty scratch directory containing these scripts. `SOURCE` is the shared front data workspace with OA GLBs, provenance, registration and the Three.js viewer dependency. `SPECIALIST` points to the sibling workspace with `predict.py` and the pinned official model in `.work`. Set `QWEN` to the local 4-bit snapshot and use MLX-VLM 0.7.12 for `side.py`. Use Node, Playwright Core on `NODE_PATH`, a Chromium executable in `CHART_BROWSER`, PyTorch with MPS, torchvision, OpenCV and the model dependencies. The pinned V2 checkpoint is checked by SHA-256 in the sibling initializer. The original assets and weights stay in the shared cache. [Source manifest and attribution](../data/provenance.json.gz), [model code](https://github.com/SpatialVision/Orient-Anything-V2/tree/73b11c9dc83e84daeb563d0c766831f2c66b0a18), [checkpoint](https://huggingface.co/Viglong/OriAnyV2_ckpt/tree/34fe2ecbdb987a0fb98437af00600f22a0fdfb99)

```sh
node render.cjs "$SOURCE"
python geometry.py
mkdir level
(cd level && node ../render.cjs "$SOURCE" level && python ../geometry.py)
export PYTHONPATH=".:$SPECIALIST:$SPECIALIST/.work/Orient-Anything-V2-73b11c9dc83e84daeb563d0c766831f2c66b0a18:$PYTHONPATH"
python specialist.py "$SPECIALIST/.work/weights.pt"
python pack.py "$SOURCE"
python analyze.py
python specialist.py "$SPECIALIST/.work/weights.pt" --natural
python pack.py "$SOURCE"
python analyze.py
python side.py "$QWEN"
python sensitivity.py
```

Both sets of 4,392 PNGs were checked for size and visible foreground. All 1,354 V2 input hashes were verified against the scored images. The archive stores the V2 azimuth logits in float16 after bfloat16 inference. Unscored directions are NaN. The original packet contains only CC BY 4.0 household assets. Local scratch files are in `/private/tmp/lab-first/front-fine`.
