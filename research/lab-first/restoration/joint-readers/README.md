# One favorite from four restorations

[choices.csv](choices.csv) gives one model favorite for each of the 200 original OPPO RefSR-18K out-of-domain groups. Join using `group` (1–200, corresponding to folders 0001–0200). The `choice` column is the canonical source letter, so C identifies `HR_C.png`. The remaining columns record the assigned packet (`reader`), model context, local filename, display order and letter picked on that display. For an order of CBAD, displayed A denotes source C. The selection covers the entire published split.

> Tap the restoration that looks most natural and stays true to the blurry original.

OPPO’s original annotators ranked four outputs with respect to **LR–HR semantic consistency** and **semantic plausibility**. They could tie nearly indistinguishable outputs. Figure 6 shows a blurry reference at left and four restorations at right. We condensed the two criteria into the single question above. Our readers returned one forced-choice letter with no tie option. This is a model observation under the short prompt. Human acceptance of its choice, relative preferences among the remaining options and phone response times require their own measurements. [Original rubric](https://arxiv.org/html/2603.24198v1#Pt0.A1.SS1) · [Published dataset](https://huggingface.co/datasets/casyssong/RefSR-18K)

## Display and blinding

Each lossless 1536 × 1024 PNG shows the reference centered at left. At right, A/B occupy the upper row and C/D the lower row. Each of the five tiles copies its original 512 × 512 RGB array. The model received the whole panel through `view_image`. Internal vision encoding resolution is unspecified. A seeded shuffle (601821) assigned all groups to three packets of 67, 67 and 66. Order is randomized within the combined assignment. Every canonical candidate appears exactly 50 times in each of the four positions. Each of the 24 candidate permutations occurs eight or nine times. Assignment depends solely on group IDs and the seed.

The initial three fresh contexts stopped saving responses after 24, 22 and 22 panels, respectively. A resume attempt in the first context produced no further rows. We kept every saved answer and supplied only the remaining ranges to fresh contexts with the same instructions in shorter blocks. The cause of the stalled sessions is unconfirmed. The context column identifies the contributing block within each assigned packet. Each packet ultimately used three fresh contexts (nine total). The first block supplied 68 responses, the second 65 and the last 67. Their ranges were 001–024, 025–045 and 046–067 in r1, 001–022, 023–044 and 045–067 in r2, and 001–022, 023–044 and 045–066 in r3. Each reader received only local numbered panels and the same instructions, without source IDs, underlying model identities, human rankings, the downstream acceptance rule or evaluation feedback. The observers were Codex model contexts. The exact hosted checkpoint is unavailable. Each panel contributed one final answer without voting across models. The source split may have appeared in pretraining. The published candidates underwent screening, and the tasks here use that same selected set. [Exact instructions and mapping](packet_setup.py)

The source favorites were A 55, B 54, C 50 and D 41. The displayed favorites were upper left 81, upper right 54, lower left 39 and lower right 26. This positional skew matters when interpreting acceptance rates. One presentation per source leaves position and image preference partly entangled. The recorded order permits a position-aware sensitivity analysis.

## Replay

From this folder, `python3 packet_setup.py` verifies all canonical choices and the deterministic randomized mapping with the Python standard library. The original source images and human rankings stay on the dataset host or in the local source cache. For new panels use the [parent study’s image-cache instructions](../README.md#reproduction-and-data-audit). `RESTORATION_CACHE` defaults to `/private/tmp/lab-first/compression` and must contain `refs/paths.json` and the SHA-addressed PNGs in `images/`. The source revision is `1dd4c309a285a976ff1e832418cf5b7e3ce6c82b`. Rendering requires NumPy, SciPy and Pillow. We used Python 3.12.13, NumPy 2.3.5, SciPy 1.18.1 and Pillow 12.3.0. [Source image terms](https://huggingface.co/datasets/casyssong/RefSR-18K/blob/1dd4c309a285a976ff1e832418cf5b7e3ce6c82b/README.md#source-data-license-information)

```sh
export JOINT_WORK=/private/tmp/oppo-favorite-replay
python3 packet_setup.py --packet
```

Give each reader just their assigned range in one folder (`r1`, `r2` or `r3`). They inspect panels in numerical order and return a headerless `answers.csv` of filename and displayed letter within their folder. For additional blinded contexts within a packet, save their rows in `part2.csv`, `part3.csv` and so on, preserving contiguous panel order. Then run `python3 packet_setup.py --collect` to generate `$JOINT_WORK/choices.csv`. New inferences can produce different preferences. To replay the recorded decisions, the reader CSVs can be reconstructed from `context`, `panel` and `shown_choice` in the archive, sorted by panel.

The renderer reuses the parent study’s [write_panel](../packet.py) and verifies every input SHA, tile size, and panel round trip. The concatenated RGB arrays have a pinned SHA-256 in the script. A separate audit inverted the mapping and compared all 1,000 tiles with their canonical original RGB values. All 1,000 source PNG hashes are distinct. A clean regeneration reproduced all 200 PNG files byte for byte. The collector checks the expected filenames in order, one letter per response, group coverage and every inverse mapping.

All nine raw response blocks reconstructed byte for byte from the archived table. Recollecting those blocks in the clean replay reproduced the same CSV. Its SHA-256 is `39c2396c57df8a0d798e6b1b4a09b60f0748dac68e9834628587a98c6fc98712`.
