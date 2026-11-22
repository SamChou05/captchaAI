# Meet me on the toy

Can two views verify that a player chose a memorable landmark on a 3D object? One blinded model observer chose both ends of a gesture on each of 60 objects. The playable demo accepted **47/60** gestures. The stricter geometric check accepted **26/60**. Among the 47 demo passes, the starting point matched **12.62%** of historical participants’ first-listed points on average, or **63.90%** when crediting any point on each person’s list. [Raw model coordinates](responses.jsonl) · [Princeton data release](https://gfx.cs.princeton.edu/gfx/pubs/Chen_2012_SPO/SchellingData.zip)

## Matching the same surface point

The packet samples three meshes without replacement from each of the 20 consecutive blocks of 20 IDs in the Princeton collection (seed 120462). A random yaw, a signed 48–72° turn, independent pitch and roll, and independently centered orthographic framing produce two 300 × 300 views per object. Selection and rendering use only the meshes. Both panels are unmarked. The observer saw a grid with ticks every 25 pixels and chose one integer coordinate in each view for “the specific spot you think [strangers] would be most likely to choose, visible in both views.” IDs conceal the original mesh numbers. The observer had the instructions and images, with one first-attempt response per object. Historical participants interacted with whole objects in a separate study.

| Measure | Model | (150,150) in both | Nearest surface pixel to (150,150) in each |
|---|---:|---:|---:|
| Both endpoints land on the surface | 60/60 | 44/60 | 60/60 |
| 3D separation ≤ 0.05 | 32/60 | 3/60 | 6/60 |
| 3D separation ≤ 0.10 | 42/60 | 8/60 | 13/60 |
| A visible in B, reprojection within 10 px and both endpoints on surface | 29/60 | 2/60 | 5/60 |
| Strict geometry | 26/60 | 2/60 | 5/60 |
| Relaxed geometry | 35/60 | 7/60 | 12/60 |
| Symmetric 3 px disks | 16/60 | 0/60 | 1/60 |
| Symmetric 5 px disks | 35/60 | 3/60 | 6/60 |
| Symmetric 10 px disks | 47/60 | 12/60 | 16/60 |
| Demo rule | 47/60 | 14/60 | 17/60 |

The **strict** rule, specified before inspecting responses, casts a ray through each endpoint to find its frontmost triangle intersection. Both rays must hit, the point from A must be visible in B, the projected A point must lie within 10 px of the B response, and the two surface points must be within 0.05 Euclidean mesh units. The **relaxed** rule uses 20 px and 0.10 units. The meshes have unit surface area. The model’s median 3D error was 0.0452 and median projected error was 7.95 px. The strict gain over nearest-center was 35 percentage points [20, 50] using a 95% paired percentile interval from 10,000 mesh resamples.

Exact visibility and integer coordinates interact at silhouettes. Of 1,502 historical lists, 568 first-listed vertices were visible in both views (37.7% after averaging within mesh). Projecting these known vertices into both views and casting back at full precision recovered all 568 to within 0.000001 mesh units. Rounding each projection to the nearest pixel passed the strict rule on only 374/568 (65.8%). A small screen displacement can move a ray into the background or onto a different part.

Two sensitivity checks allow error in both endpoints. The symmetric rule searches for one surface sample visible in both views within the stated radius of each click, considering all mesh vertices and rays through integer pixels around both clicks. Its finite search can miss a valid subpixel solution. The demo snaps an off-object click to the nearest foreground pixel within 10 px, then searches foreground pixels within 10 px of the first anchor. One must project within 10 px of the second anchor, with at most 0.015 units of occlusion depth at the rounded target pixel. It stores the target coordinates in 8-bit channels. The two 10 px rules agreed on every model response. The demo gain over nearest-center was 50 points [33.3, 65.0].

The three playable examples were selected for recognizable forms from the montage before the observer’s choices were examined. All three happened to be among the 13 failures. The model chose opposite arms on the bear (P010, 157 px error), opposite ends of the dolphin (P025, 262 px) and different appendages on the ant (P033, 47 px). Each starting point was visible in the other view.

## Agreement with historical participants

For each object and participant file, score the distance from the model’s A surface point to the first-listed vertex or the nearest vertex in that person’s set. Credit one vote within the stated radius, average over files within each mesh, then average across meshes. The archive documents each file as a set of zero-based vertex IDs. Chronological click order is unverified. The full-set measure allows several chances per participant. The historical denominator includes selections outside the new views.

| Historical match | Model, all 60 | Nearest center, all 60 | Model, 47 demo passes | Model, 13 demo failures |
|---|---:|---:|---:|---:|
| First-listed within 0.05 | 11.63% | 0.71% | 12.62% | 8.08% |
| First-listed within 0.10 | 16.46% | 2.11% | 18.26% | 9.94% |
| Any listed within 0.05 | 61.49% | 15.43% | 63.90% | 52.79% |
| Any listed within 0.10 | 80.95% | 39.13% | 83.93% | 70.16% |

At 0.05, the difference between accepted and rejected gestures was +4.53 points [−2.36, +10.78] for first-listed agreement and +11.11 points [−8.77, +30.62] for any-listed agreement. These exploratory intervals resample accepted and rejected meshes separately. The groups contain different objects, so the differences can reflect how easily each object elicits a common landmark. Counting strict geometry failures as zero gives overall yields of 6.58% for first-listed and 29.41% for any-listed, versus 0.45% and 3.36% for nearest-center.

The historical data establish how frequently people marked nearby points with free object viewing. Fresh paired-view human success, completion time, touchscreen precision and the effect of filtering multiple responses **on the same object** remain unmeasured. One model pass leaves model-to-model variability open. Center guesses are simple spatial controls. The model can choose its own easiest landmark. A geometry pass establishes compatibility with the selected tolerance, and the historical overlap measures the separate property of salience.

## Reproduce

Download the original archive for noncommercial research (SHA-256 `406e394f30040d8118bdcf188f239b6731874ca8a395ad8103ddee13e1820a08`). From this directory, run with Python 3.12, NumPy 2.3.5, Pillow 12.3.0 and a C++17 compiler available as `c++` on macOS or Linux. The scripts compile the shared ray kernel in a temporary directory. [Schelling Points on 3D Surface Meshes, Chen et al. (2012)](https://gfx.cs.princeton.edu/gfx/pubs/Chen_2012_SPO/)

```sh
python3 -B packet.py /path/to/SchellingData.zip /tmp/toy-views
python3 -B score.py /path/to/SchellingData.zip /tmp/toy-views
```

The first command produces a `blind/` directory containing only instructions and 60 images when run in a fresh output directory. The manifest and montage stay in its parent. Give a new observer only the blind materials and pass their answer file to the scorer with `--responses path/to/responses.jsonl`. By default scoring replays the archived model answers, prints the summary and writes per-object `scores.jsonl` to the output directory. Verification reproduced all 60 original images, the camera manifest, montage and item scores byte for byte. Running the inline demo’s JavaScript matcher with its encoded maps independently reproduced all 60 demo decisions.
