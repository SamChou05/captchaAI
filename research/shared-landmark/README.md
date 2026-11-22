# Meet me on the toy

Pick a spot on a toy that a stranger would remember. Touch that spot again on a rotated view. The renderer knows which pairs of locations correspond. The visitor chooses a landmark from many valid ones. A follow-up player could see the chosen sticker in one view and find it in another. The first player effectively designs a trial for the next player. A graphics team could use the resulting distribution to place handles on 3D assets. A vision team could use the replayable trials to measure whether a model follows a particular part through rotation.

**Keep the landmark idea for research.** Five archived human marks on a new shape improved the selection of a landmark that other people also marked. In a new paired-view experiment, a blinded Codex observer matched a freely chosen point on **47 of 60** shapes under the demo's touch tolerance. First-time human success and latency on that same task are open questions. [Paired-view study](views/)

## Predicting where people will mark a shape

Chen and colleagues asked participants to rotate a mesh and mark points that other people might also select. The archive contains 9,965 retained point lists with 201,304 marks across 400 shapes. Participants could revise their choices. The payment scheme encouraged agreement and at least ten marks. The paper reports filtering sessions based on count, rotation and speed. The public lists lack timestamps and camera positions. We use **the first listed mark** as a proxy for one submission. The first retained mark could differ from the first attempted click. The paper discusses a subset of 380 shapes. We used all 400 IDs present in the public files, with 23–30 lists apiece. The source permits noncommercial use. [Research paper](https://gfx.cs.princeton.edu/gfx/pubs/Chen_2012_SPO/paper.pdf) · [Project and data](https://gfx.cs.princeton.edu/gfx/pubs/Chen_2012_SPO/index.php)

For a new shape, select **one anchor** using geometry alone or geometry plus the first-listed marks of one, three or five pilot participants on that shape. Score by the fraction of other participants who chose a point nearby. “First” uses only the stranger's first-listed mark. “Any” checks their entire list of about 20 marks on average. These are separate prediction objectives. Proximity means Euclidean distance ≤0.05 in mesh units, where the square root of surface area is one. Opposite sides of a thin feature can count as nearby. Scores average shapes equally.

| Anchor selection on the new shape | Agreement with first mark | Agreement with any mark |
| --- | ---: | ---: |
| Random surface candidate | 0.78% | 13.91% |
| Farthest candidate from surface centroid | 11.63% | 71.74% |
| Learned from geometry and human responses on other shape categories | 13.28% | 75.13% |
| Learned + one pilot mark on this shape | 15.07% | 72.95% |
| Learned + three pilot marks | 17.83% | 77.49% |
| Learned + five pilot marks | **19.88%** | **81.79%** |
| Five pilot marks alone | 18.80% | 78.29% |

Five marks raised first-mark agreement by **6.60 percentage points [3.93, 9.51]** and any-mark agreement by **6.66 points [2.68, 10.86]** across held-out categories. When other shapes from the same categories were available for training, the gains were 4.77 points [2.41, 7.60] and 6.71 points [2.14, 12.54]. One pilot mark had mixed effects. Exact agreement with one stranger's first choice is uncommon, even after aggregation. The game scores geometric consistency independently of popularity.

## Transfer to a different annotation study

NIST asked participants to mark 3D points of interest under a separate protocol. We identified **22 corresponding assets with 492 NIST point lists** by fitting an orthogonal transform, scale and translation between meshes with the same vertex count. Every indexed vertex must align within 0.0001 mesh units. This deliberately conservative subset depends only on geometry. We mapped the continuous NIST marks to Princeton coordinates, kept the Princeton-trained predictor and its weights fixed, and scored the fraction of NIST participants with any mark within 0.05. [NIST study and data](https://data.nist.gov/od/id/mds2-2208)

Geometry scored **72.16%**. Adding one Princeton first-listed mark gave **68.70%** (−3.46 points [−6.98, −0.70]), three gave **76.31%** (+4.15 [−1.49, 12.24]), and five gave **75.95%** (+3.80 [−3.82, 12.84]). Each estimate averages 256 pilot draws per shape. Intervals resample the 22 shapes. The study changes the participants and instructions while keeping the assets fixed. The direction and size of the five-mark gain across protocols remain uncertain.

## What the game could collect

The proposed record consists of asset revision, two camera poses, the two input coordinates, the corresponding 3D surface points, geometric match, elapsed time and skip. Preserve all plausible landmarks, including symmetric alternatives. Human agreement supplies a distribution of candidate anchors. A second visitor locating a displayed sticker could establish which anchors are easy to recognize across views. Compare that outcome for geometry-selected and human-selected anchors on identical pairs, with independent viewers. The same comparison can use a blinded model as an initial reader. For a consented phone study, compare one drag with two taps, randomize view separation, and record first attempts including failures and skips. The public study's long-form participant task and our model's paired-view task measure different behaviors.

The renderer can generate observations from new viewpoints and score a point action using geometry. With a fixed source sticker and a single target action this is a one-step decision problem. Giving an agent camera controls and a limited number of turns would create a sequential environment. The human contribution would be the distribution of goals and evidence of which goals are legible. Checking geometry for a freely selected point by itself allows the visitor to choose any easy location.

## Method and reproduction

We sampled 512 spatially dispersed vertices per mesh from a pool of up to 2,048 using farthest-point sampling. A separate area-weighted sample of 4,096 points supplies 25 rotation-invariant geometric features, including distance to the centroid, absolute principal-axis coordinates, and local shape statistics at 16, 64 and 256 neighbors. Two histogram gradient-boosted regressors predict first-mark or any-mark frequency per candidate. They fit 90 iterations, 15 leaves and L2 penalty 1. Five folds contain four 20-shape categories apiece. Each fit uses 12 categories for training, four for tuning, and four for evaluation. The optional within-category repeat allocates four shapes from each category to each fold. A model using richer features or pretrained representations could give a stronger baseline.

For each of 24 draws per shape, reserve five lists as pilots. Use the first one, three or five pilot first marks, always scoring on the other 18–25 lists. Add a Gaussian kernel density (width 0.05) from the pilot marks to the prediction, with its weight chosen on the tuning fold for the corresponding metric and budget. Choose the best of the 512 candidates. The intervals resample whole categories 10,000 times, holding fitted models, folds and pilot draws fixed. Participant IDs across assets are unavailable. The analysis is exploratory. The within-category and external tests followed the primary result.

Use Python 3.12, NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1. Save the two archives in an external data directory. The scripts verify their SHA-256 hashes. From this folder, set `study_dir` to that directory and run the commands below. [Princeton archive](https://gfx.cs.princeton.edu/gfx/pubs/Chen_2012_SPO/SchellingData.zip) · [NIST archive](https://data.nist.gov/od/ds/mds2-2208/3DInterestPoint.zip)

```sh
python3 prepare.py "$study_dir/princeton.zip" "$study_dir/features.npz"
python3 analyze.py "$study_dir/features.npz" > "$study_dir/results.json"
python3 analyze.py --within-category "$study_dir/features.npz"
python3 transfer.py "$study_dir/princeton.zip" "$study_dir/nist.zip" "$study_dir/features.npz" "$study_dir/results.json"
```

The main analysis writes the geometry predictions alongside the features for external scoring. A clean rebuild reproduced every feature and distance array and all reported scores. The model observer's points are stored separately with the paired-view protocol.
