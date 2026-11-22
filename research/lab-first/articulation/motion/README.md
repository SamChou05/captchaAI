# Does choosing a hinge improve a simulated cabinet?

**I would drop “Tap the cabinet that opens correctly” as a verification game.** After calibrating a single default on nine reviewed panels, a geometry rule matched 185 of 189 approved hinge sides on different objects. Correcting the remaining choices perfectly would reduce average panel path error from 7.97% to 6.84% of door width. Two cabinets produced identical simplified views for both candidate motions and had opposite approved answers.

## What the tap buys

Artiverse builds interactive assets for simulation. A reviewer edits joint parameters, then a second reviewer checks the object in motion. Our proposed tap selects the hinge edge of a segmented panel by comparing two outward swings. That selection sets a simulator parameter and changes the trajectory of the door and its handle. We have the final approved joints. The original proposals, independent votes on our two alternatives, visitor times and policy outcomes are open. [Artiverse workflow and simulation experiments](https://arxiv.org/html/2605.24403v1) · [Official viewer](https://aspis.cmpt.sfu.ca/artiverse_viewer/) · [Original review records and first sample](../data/README.md)

## Replication

The first sample contained 100 eligible panels from 58 of 96 assets. A rule chose the edge closest to a named hinge, opposite a handle, or on the outside of a paired door. It agreed with the approved pivot on all 91 panels with those cues. Of nine panels that needed a default, six had the hinge on the high-coordinate side. We froze that default before collecting the replication and made no further adjustments.

We selected 32 fresh source IDs each for wall cabinets, sink cabinets, refrigerators and room doors, using a fixed hash and excluding all first-sample IDs. We retrieved all 128. Of 198 vertical hinged panels, 195 from 109 assets had at least 90° of travel starting at a closed limit. The calibrated rule matched 191/195. Four assets shared normalized part bounds with the first sample. Excluding them leaves 189 panels on 105 assets, representing 101 distinct sets of bounds. Similar designs can still share a manufacturer or family.

| Selection on the 189 held-out panels | Side matches | Mean path error |
|---|---:|---:|
| Fixed geometry, low-coordinate default | 169/189 | 12.12% |
| Geometry, default calibrated on nine labels | 185/189 | 7.97% |
| Geometry, Codex decides 20 panels without cues from simplified views | 177/189 | 10.78% |
| Geometry, Codex decides those 20 from a second look with textures | 182/189 | 8.97% |
| Always choose the side nearest the approved pivot | 189/189 | 6.84% |

On the 20 panels without cues, the calibrated rule scored 18/20. Blinded Codex scored 10/20 on flat views and 15/20 on a second look with textures. It matched all 20 randomly sampled renderable controls in each condition. Each choice used three still frames per motion, shuffled independently by condition. The second read combines extra visual detail with repeated exposure. The rule uses the full segmented geometry available to a lab. The reader sees rendered frames only. These comparisons address lab utility and automated readability. First-time visitor performance requires a separate measurement.

For pairs A004p4 and A032p3, the six flat RGB frames were pixel-identical after aligning the candidate order. Their published pivot choices differ. The textured renders differ. A scoring key based on the approved side therefore penalizes at least one of two identical flat responses. [First object](https://aspis.cmpt.sfu.ca/artiverse_viewer/#/m/wall_cabinet/3dw/16d4177524ad115929a50a2b3c5e5b6) · [Second object](https://aspis.cmpt.sfu.ca/artiverse_viewer/#/m/wall_cabinet/3dw/fc3b0dddbae1cf7a29a50a2b3c5e5b6)

## Trajectory calculation

We rotate the same panel center around the approved axis and each proposed axis at one-degree intervals through 90°. We take the RMS distance between paths, divide by panel width, average within each object, then average objects equally. Perfect side selection reduces the calibrated rule's error by **1.13 percentage points of width** (95% interval 0.00–2.53, 5,000 resamples clustered by normalized part bounds). On 166 cabinet and refrigerator doors the change is 4.76% to 3.31%. On the 133 with one identifiable nearby handle, the handle path changes from 5.12% to 3.37%. All 23 room doors have the correct side, yet mean path error is 19.40%. Allowing an oracle to also reverse the swing reduces that to 4.15%. These are geometric consequences conditional on knowing the moving part, joint type and travel range. Testing improvement in a robot policy requires running that policy.

## Reproduce

With Python, NumPy and SciPy, run these commands in this directory. The two JSON inputs contain public object keys, numerical joint parameters, proposed pivots, geometry fingerprints and the mapped blinded model choices.

```sh
python3 paths.py discovery.json
python3 paths.py fresh.json
python3 paths.py fresh.json --exclude discovery.json
```

To reconstruct the selection, `python3 roster.py FIRST_SAMPLE_DIR` reads the original roster and the four public category indices. The resulting IDs are in `roster.json`. Run the companion collection and geometry scripts in a fresh directory with that roster, allowing GLB JSON headers up to 4 MiB for the largest asset. `python3 inputs.py DIR` extracts the trajectory inputs. Add `--reader reader.csv` for the original blinded packet or `--predictions predictions.csv` for the second packet. The fingerprint sorts all part boxes after translation, uniform scaling to longest dimension one, and rounding to 0.001. It excludes joint parameters and part identifiers. Only the two numerical inputs are needed for the reported trajectory comparison.
