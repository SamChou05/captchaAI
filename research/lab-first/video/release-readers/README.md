# Does one more viewer help choose a video?

On 1,650 pairs, adding one archived judgment to a predictor with both new Codex rankings raised expected agreement with a separate vote on the same pair from **55.43% to 56.49%**. On the 150 pairs with an additional direct, order-balanced Qwen judgment, the gain was **0.16 percentage points**, with a 95% interval of **−1.12 to +1.51**. One vote improved the estimated preference probability in both samples. Five votes gave a clearer gain in picking the winner. These measurements concern complete-video human votes and familiar generators on held-out prompts. The value of a one-second human judgment needs a separate test.

A companion study uses votes from distinct pilot prompts to choose one generator for future prompts. [Release selection study](RELEASE.md)

## Votes added to an automated predictor

The original predictor combines Kling VideoReward, pointwise Qwen and generator identity, with paired Qwen in the 150-pair subset. We add the signed differences between the two clips’ ranks in the full and middle-second readings. Every predictor is calibrated on historical votes for other prompts. The two samples differ in both judge availability and the number of training pairs. All changes below are percentage points relative to the corresponding zero-vote predictor. [Earlier analysis](../README.md) · [Complete results](pair-results.json)

| Comparison set and predictors | Agreement, zero votes | Add one vote (95% interval) | Add three votes | Add five votes |
|---|---:|---:|---:|---:|
| 1,650 pairs, original | 54.38% | +1.31 [+0.34, +2.32] | +2.50 [+1.06, +4.11] | +3.33 [+1.58, +5.37] |
| 1,650, add full ranking | 55.61% | +0.69 [+0.19, +1.15] | +1.63 [+0.83, +2.39] | +2.32 [+1.30, +3.36] |
| 1,650, add both rankings | 55.43% | +1.06 [+0.33, +1.83] | +1.92 [+0.89, +3.02] | +2.59 [+1.31, +4.00] |
| 150 disjoint pairs, original | 54.63% | −0.44 [−1.78, +0.86] | +1.25 [−0.65, +3.14] | +2.49 [+0.05, +5.12] |
| 150, add full ranking | 56.37% | +0.38 [−1.38, +2.51] | +1.17 [−0.72, +3.47] | +1.76 [−0.24, +4.19] |
| 150, add both rankings | 56.29% | +0.16 [−1.12, +1.51] | +1.18 [−0.29, +2.64] | +1.85 [+0.16, +3.53] |

For the predictor using both rankings, one vote reduced mean squared probability error (Brier score) from .24534 to .24404 on all pairs and from .24530 to .24431 on the 150. The latter difference was −.00098 [−.00185, −.00015]. The agreement with the remaining majority on the 150 shifted by −0.90 points [−5.11, +3.10]. A lab estimating vote shares and a lab making a binary decision therefore face different levels of uncertainty.

We reuse the five outer folds of the [original analysis](../compare.py). All pairs sharing a prompt are held out together, grouping 25 source images into 24 prompt groups. For each outer fold, inner held-out predictions on the other prompts determine the panel weight by minimizing squared error. For each test pair we compute the exact expectation over panels of one, three or five randomly drawn archived votes without replacement, then evaluate against a separate remaining vote. Pairs have equal weight. We bootstrap the 24 prompt groups 5,000 times, conditional on fitted predictors and the observed readers. Respondent IDs are unavailable, so the separation is by vote record. The split retains generator identities across folds. Results concern pairwise selection.

## How Codex judged the clips

Rapidata asked people comparing two complete clips, “Which video has more glitches and is more likely to be AI generated?” The generation prompt was hidden. We used the full set of twelve generators that covered all 25 reference images, giving 300 clips, 1,650 pairs and 128,921 votes. The subset with paired Qwen judgments has 150 pairs and 12,090 votes. [Rapidata dataset, revision 5515cecb](https://huggingface.co/datasets/Rapidata/image-to-video-realism-human-feedback-benchmark/blob/5515cecb59e18b018775b2e58b2de5989b4ad43c/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Six Codex readers identified themselves as GPT-6-based, with the precise snapshot unspecified. Three readers per condition each ranked all 12 candidates for 8–9 scenes. Each reader saw three sheets per scene, with four lettered rows per sheet and eight chronological frames per candidate. The [reader instructions](instructions.txt) use the original question and allow ties. Individual clip identities, generator labels, prompts, other scores and human judgments were hidden. The readers had some broader study and dispatch context through their chats. Each produced a single ranking per scene. The third full-window reader retried saving S22 after a syntax error, before inspecting S23.

We chose the windows before inspecting the sheets. For a clip of duration D, we sampled the displayed frame at the midpoint of each of eight equal bins across [0, D) or [D/2 − 0.5s, D/2 + 0.5s). Durations range from 5.041 to 6.583 s. Every candidate has eight distinct frame indices in each condition. We scaled frames to fit 220 × 160 pixels with intact aspect ratio. A fixed shuffle (seed 491832) assigned scenes S01–S25 to packets of 9, 8 and 8. Independent permutations assigned letters A–L within each scene and condition. The readers inspected the complete sheets with view_image. The lists expose ten additional candidates compared with a pairwise question. Still frames can miss transient artifacts visible in playback.

The raw full ranking agreed with 54.32% of individual votes and 59.97% of majorities. The middle-second ranking agreed with 53.02% and 57.27%, respectively, counting ties as half. The two versions agreed on 1,054 of 1,606 pairs decisive in both (65.63%). They shared a top-ranked candidate in six of 25 scenes. The two versions vary temporal coverage, frame density, reader and candidate order, so this comparison includes reader variability.

## Reproduce

Run `python pair.py` with Python 3.11+, NumPy and SciPy. It uses [rankings.csv](rankings.csv) with the original [pair table](../scores.csv.gz) and checks that the previous estimates reproduce. Rank 1 is best, rank 12 worst, with tied candidates assigned the mean of the positions they occupy. A positive rank(clip2) − rank(clip1) favors clip1. The scene and clip columns match the pair table directly.

To recreate the packets, run `uv run --with av==19.0.2 --with pillow==12.3.0 python /absolute/path/to/render.py` from an empty working directory. The renderer fetches the 300 source videos or accepts `--clips /path/to/clips` for local files named by clip ID. The [media manifest](media.csv.gz) records source URLs, byte hashes, durations and zero-based source frame indices for each condition. Clip ID is the first 16 hex characters of SHA-256 of the URL. Scene is the first 12 of SHA-256 of the reference image bytes. We validated all 1,650 scored rows against six hash-verified source shards and checked that each condition covers all 300 clips exactly once. The SHA-256 of the concatenated raw SHA-256 digests of the 150 JPEG sheets in sorted relative path order is `82d755e2b9e329bc4a7bc42bb24bf51d1996788ae5e51ea01208828a8ac85672`.

Give each new reader only its own packet folder. Run `python /absolute/path/to/collect.py` from the working directory after all six rankings.txt files arrive. It validates every scene and candidate before writing the joined CSV. The archived CSV preserves the complete orders and ties.
