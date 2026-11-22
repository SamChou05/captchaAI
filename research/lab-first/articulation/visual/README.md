# Can one visual judgment resolve a cabinet hinge?

**The strongest automatic comparison recovered 18 of 20 approved sides on doors where the geometry rule fell back to a default. The blinded model observer recovered 10 with blue doors and 15 on a second look with the original materials.** All methods recovered 20 of 20 on the cued controls. Every default for which the textured observer reported a visible cue was already correct under the historical prior. These are model judgments against curated asset annotations. First-time human accuracy, latency and incremental value remain open. [Artiverse project](https://3dlg-hcvc.github.io/artiverse/) · [Public viewer](https://aspis.cmpt.sfu.ca/artiverse_viewer/) · [Dataset card and source terms](https://huggingface.co/datasets/3dlg-hcvc/artiverse)

## Sample and blinding

The replica contains 128 objects with source IDs disjoint from the previous 96. Among 198 vertical revolute doors, the parent's static rule found 20 with no detected hinge, off-center handle or outer placement. We took all 20, from 14 objects. We also sampled 20 of 96 eligible cued hinges without replacement, restricting these control GLBs to 1,500,000 bytes each. Controls come from 18 objects, with 14 handle and 6 outer-position cues. The 32 selected downloads totaled 37,878,904 bytes. Sampling used Python seed 714821 on sorted source IDs. The controls estimate performance on this size-restricted sample. The 50/50 mix intentionally oversamples defaults relative to the full roster.

Each candidate rotates the same door and its attached parts outward through 45 degrees about one of the two vertical edges of its static bounding box. The columns show 0°, 22.5° and 45° with identical lighting and a common camera and crop. The primary prompt asked which animation showed the blue door opening around its intended hinge. The original-material pass referred to the moving door. The original-material condition used the same camera, poses and segmented part graph. It preserved the glTF materials with a metalness cap for visibility. [Blinded panels and instructions](packet.zip)

A single Codex model observer in the same chat as the previous 59-item study viewed each whole panel with `view_image`, recording a forced answer, P(A) in integer percent, a cue flag and a short cue name. The observer knew the design and aggregate sampling strata. Preparation code read joint type and axis for eligibility and a count of proposals by cause. Approved pivot locations, preferred sides and per-item cause/identity mappings stayed hidden from the reader. Order and orientation were randomized separately in each condition (seeds 624813 and 994820). The blue read was frozen before the textured read. Both reads and the mapping back to original poses were frozen before inspecting the curated keys. The fixed order of conditions allows recognition and practice on the second read. The exact model snapshot was unavailable. [Blue answers](flat.csv) · [Textured answers](texture.csv) · [Mapped predictions](predictions.csv) · [Freeze hashes](FROZEN.sha256)

## Which side agrees with the annotation?

The reference is the candidate with the smaller perpendicular pivot-to-annotated-axis distance. An additional validity test requires a distance within 10% of door width and a 45° sweep in the annotated angular range. All 20 defaults passed validity. Two controls (A099p2 and A124p2) had correct pivots with out-of-range swings. Every method thus got 18/20 usable control motions and 18/18 correct among valid controls. The curated side is an agreement target. For visually symmetric doors, physical intent can be ambiguous. [Reference outcomes](references.json) · [Detailed scores](scores.json)

| Method | Default pivots | Cued pivots | Default Brier loss |
|---|---:|---:|---:|
| Static geometry, low-edge fallback | 2/20 | 20/20 | 0.9000 |
| Category prior from 9 previous defaults | 17/20 | 20/20 | 0.2267 |
| Pooled prior from 9 previous defaults | 18/20 | 20/20 | 0.2157 |
| Category prior from 42 previous centered doors | 18/20 | 20/20 | 0.1143 |
| Blue-door reader | 10/20 | 20/20 | 0.2027 |
| Original-material reader | 15/20 | 20/20 | 0.1570 |

The historical policies apply only on defaults and use the geometric choice elsewhere. Five of nine earlier defaults (seven objects) had viewer-right hinges. The pooled prior uses a Beta(1,1) frequency, and the category prior adds four pseudo-observations at this pooled rate. The category-smoothed model and its pooled prior were specified before unsealing. We also report the intermediate pooled choice on its own. The 42-door prior is an exploratory sensitivity using all previous centered doors (absolute offset ≤3% of width), including those with handles. Of those, 32/42 were viewer-right, including 12/16 refrigerator doors. Its parameters use only the earlier roster. Geometry probabilities are hard 0/1.

- On this replica, 18/20 defaults have viewer-right approved pivots, including all 12 refrigerator doors on six objects. The pooled prior achieved 85.7% when each object was weighted equally, compared with 35.7% blue and 64.3% textured. On door-weighted accuracy the textured reader trailed the pooled prior by 15 percentage points, with a paired object-bootstrap 95% interval of [−43.8, +10.0]. Intervals use 40,000 draws of whole test objects and condition on fixed historical fits. The small earlier cohort leaves the prior itself uncertain.
- Of the five extra correct answers in the second pass, three were changes of forced choice at 50% probability on both reads. The two substantive changes were the two doors of one refrigerator, A092. On the flat render the reader interpreted a small feature as a pull and chose the opposite hinge. On the textured image it looked like a badge and the reader weakly favored the right hinge. Scoring ties as half credit gives **14/20 blue and 16/20 textured**. The two exceptions to the pooled right-side prior were 50–50 on both reads.
- The reader identified a cue for 7/20 defaults on each read, spanning four objects per read. It recovered 5/7 sides in blue and 7/7 with texture. All seven textured cues were apparent recessed grips on refrigerators. Overriding the pooled prior only on flagged items produced **16/20 blue and 18/20 textured**. The textured policy changed zero decisions. It improved the centered prior's Brier loss from 0.1143 to 0.0992. A post hoc control randomly reassigning the hybrid probabilities within category has exactly the same expected loss, 0.0992, because all refrigerator labels coincide. This sample cannot distinguish locating a grip from simply putting more confidence on the refrigerator prior.

## Reproduction

`predictions.csv` joins to the replica's `.work/hinges.json` on `id`. The `flat_pose` and `texture_pose` columns are the original candidate indices 0 (low coordinate) or 1 (high coordinate). The `*_p1` columns hold P(index 1) in integer percent. The blind CSVs are headerless with ID, A/B, P(A), cue flag and cue name. The ZIP contains 80 PNGs and two instructions, without mappings or labels. Give a fresh observer just one extracted packet directory. The public preview assets are subject to their original source licenses. The meshes stay in the local scratch directory.

For a fully offline rescore, copy this folder into scratch and run the following with Python 3.12 and NumPy. The mappings and labels are separate so answers can be mapped independently.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c FROZEN.sha256
python3 map_answers.py
shasum -a 256 -c PREDICTIONS.sha256
python3 score.py
```

To rebuild the panels, set `STUDY_BROWSER` to the headless Chromium executable and put Three.js 0.180.0 and playwright-core 1.58.2 in `.work/modules/node_modules`. We used Node 22.15.1, Chrome for Testing 151.0.7922.34, Pillow 12.3.0, NumPy 2.3.5, SciPy 1.18.1 and Requests 2.33.0. The renderer adapts the earlier articulation renderer for matching textured motion panels. It serves local modules and selected GLBs in a headless context. The packet generator uses the earlier sheet format. With the original scratch files present, the following reuses the cached meshes.

```bash
mkdir -p .work
ln -s /private/tmp/lab-first/articulation/.work/modules .work/modules
ln -s /private/tmp/lab-first/motion-asset/visual/.work/models .work/models
export NODE_PATH=.work/modules/node_modules
python3 meshes.py
python3 packet.py --jobs
node render.cjs
python3 packet.py
```

`meshes.py` uses the preselected public URLs in `sample.json` to fetch missing meshes. It checks their headers, sizes and stored hashes. Optional `sample.py` regenerates the sample from `$REPLICA/assets.json`, its static glTF headers and the parent's geometry module. `score.py --export` regenerates the separate references from the earlier and replica directories, set by `EARLIER` and `REPLICA`. We checked all 32 GLB headers against the parent's geometry files, and independently regenerated the sample, all 80 panel PNGs, mapped decisions, references and scores byte for byte in scratch. Both columns start at identical pixels and have distinct final frames in every panel.
