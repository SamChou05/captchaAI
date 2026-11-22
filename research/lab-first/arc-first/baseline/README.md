# Opening inputs in the ARC-AGI-3 public human baseline

[original.jsonl](original.jsonl) contains **317 human runs across 24 games** with a recorded initial reset and board. Of these, 278 reached level one and 135 won the game. **Zero cleared level one in three inputs, 13 did so by eight inputs, and 58 by sixteen.** The median logged time to the first input was 7.69 s. Among level-one completers, the median to completion was 40.61 s and the fastest was 4.79 s. These are empirical results for the original demo openings.

## Coverage and provenance

| Source | Human runs | Games | Cleared level one | Full wins |
|---|---:|---:|---:|---:|
| ARC Prize public table | 342 | 25 | — | 145 |
| Raw JSONL archive and Parquet conversion | 340 | 25 | 300 | 144 |
| Recorded opening reset, primary | 317 | 24 | 278 | 135 |
| Opening reset absent, action-only sensitivity | 23 | 5 | 22 | 9 |

ARC Prize describes a first-run study with a 90-minute session budget and a single attempt per environment. Its article distinguishes 458 participants across the study from the 342 public demo plays. The public replays contain both wins and incomplete runs. The two downloadable mirrors agree on all 340 anonymous records, including every extracted input, relative time, first-level result and full win. Their per-game play and win counts match the official table on 24 games. For `g50t`, the mirrors contain 12 runs and 2 wins, and the official table lists 14 and 3. We joined the 250 links in the article’s top-ten-per-game table to the raw JSONL filenames locally. **248 matched**, including 19 of the 23 runs missing a reset. All 248 reached the listed level. Both absent links belong to `g50t`, with listed levels 5 and 7. Their action histories remain missing. The table confirms a subset of replay identities, and the source release identifies the cohort as human. The analysis unit is a run. [Official study and table](https://arcprize.org/blog/arc-agi-3-human-dataset) · [Raw JSONL mirror](https://www.kaggle.com/datasets/magicsword001/arc-agi-3-public-demo-human-testing) · [Pinned Parquet mirror](https://huggingface.co/datasets/magic-sword/arc_agi_3_public_demo_human_testing/tree/455b7c58eaa9d5ea05f91cd1b5b603121599e758) · [Count audit](counts.csv) · [Link audit](provenance.json)

The [23 unanchored runs](legacy.jsonl) comprise all 12 `cn04` runs, plus 2 `dc22`, 2 `lf52`, 3 `m0r0` and 4 `tr87`. Their raw JSONL opens with an action result. The number of recorded inputs matches the reported total on all 23. In all 22 that clear the first level, the one-based raw count exceeds the reported `actions_by_level` count by one, consistent with indexing from zero in files lacking a reset. One `m0r0` final summary reports zero levels after a recorded first-level completion. The extract uses the first raw completion. Each elapsed time is null because the initial display time is unavailable. Joining the two files supports a sensitivity check across all 340 **recorded** sequences. Completeness before the first logged action remains unverified for these 23.

## What each field measures

Each row gives the four-character `game`, the first up to 16 `actions`, corresponding `times_s`, `level1` and `won`. A click is `[6,x,y]` in integer board coordinates 0–63. Other inputs are `[id]`. We omit the opening reset and retain all subsequent inputs, including resets and action 7. The primary prefixes contain 4,974 inputs, including 34 later resets and 10 action-7 inputs. Thirteen runs end before input 16. We count one input for each result event, regardless of its number of animation frames. The first event anywhere in the run with `levels_completed >= 1` determines the one-based `level1.actions`. If the record ends before a clear, the count is null and `completed` is false. `won` means that a raw event reached the full-game win state. All 317 primary completion counts, completion flags and full wins agree with the summaries. In two `sb26` runs the full log has three more inputs than the reported total, with agreement on the first-level count.

| Input number | Runs reaching input | Median elapsed | Reached within 3 s |
|---|---:|---:|---:|
| 1 | 317 | 7.69 s | 41 |
| 3 | 314 | 10.92 s | 1 |
| 8 | 313 | 17.32 s | 0 |
| 16 | 304 | 27.93 s | 0 |

Elapsed time is the difference between the logged result timestamp and the initial reset-result timestamp. The latter is the earliest recorded board and serves as a proxy for first visibility. Actual screen onset, key-down and processing delays are unobserved. All primary prefix times are monotone. The table conditions on reaching the indicated input. A short run ends at the last logged input. [Timing and consistency audit](audit.json)

## Comparability with the later study

The separate think-aloud release contains **144 successful human runs** from 64 participants and **250 model runs**, with successful and unsuccessful model trajectories. All 144 people’s runs and 234 model runs clear level one. Human participants received interface training and verbalized their reasoning. This selection and procedure affect any comparison with the original first-run cohort. The tables here use only numeric frames, actions and outcome metadata. [Liu et al.](https://arxiv.org/abs/2610.34523) · [Pinned comparison data](https://huggingface.co/datasets/hellohawaii/ARC3-human-think-aloud/tree/39166afb488d06fe34d19b1ea3c47928ba506c66)

We compared the final 64 × 64 board after each action, including the final frame of any animation. A shared prefix requires all input codes and click coordinates from the start to match exactly. Each count below represents one target run at one depth from 1 to 16, counted once if any source run shares its history. Prefixes within a run are dependent. All observed source runs with a given history agreed on the resulting board.

| Source → comparison | Starting boards | Equal result boards / shared prefixes | Games with shared prefixes |
|---|---|---:|---:|
| Primary → think-aloud humans | **138/138 exact** across 24 games | **216/219** | 22 |
| Primary → models | Model files begin after an action | **349/349** | 22 |
| All 340 → think-aloud humans | Initial board absent for original `cn04` | 234/237 | 23 |
| All 340 → models | Model files begin after an action | 402/402 | 23 |
| Think-aloud humans → models | Model files begin after an action | 303/303 | 21 |

All three shared-history discrepancies come from **one `s5i5` sequence**, at depths 1, 2 and 3. Each board differs by **two of 4,096 cells**. The starting boards agree. The cause is unresolved. The primary comparison has no exact first-action overlap with later humans for `ft09` and `r11l`, or with models for `ft09` and `s5i5`. Overlap reaches depth 16 in only two games for each primary comparison. For the legacy cohort, 16/23 runs have an opening action shared with a later human, spanning all five affected games. Their 30 shared prefix results all match. These checks support the observed openings. Unobserved paths, later levels and exact software build equivalence remain open. The original release contains one hash-qualified game build per game, listed in [counts.csv](counts.csv). The later numeric timelines identify games by slug. [Per-game alignment](alignment.csv)

The later human timelines contain a start frame, animation frames and an action or undo result. We retain the last result per actual input and use the first segment for multi-session records. In one `ft09` opening the observed history includes five undo events and differs from the canonical sequence. The audit treats those interface undo events as distinct from native game action 7. Three observed input lists, one each in `cd82`, `g50t` and `s5i5`, contain out-of-order turns in the first 16. Sorting these three by turn exactly reproduces the timeline action order. The model timelines explicitly mark their frames as after-action. [Numeric source audit](source_audit.json)

## Reproduction

Use a scratch copy of this directory and place the parent [official_counts.csv](../official_counts.csv) alongside the scripts or one directory above them. Python 3.12 with pyarrow 26.0.1 suffices for the extraction. The seven Parquet files total 474,770,284 bytes. [download.py](download.py) verifies the SHA-256 of every shard in [basefiles.json](basefiles.json). [extract.py](extract.py) processes one row at a time and omits frame arrays when parsing the full event log.

```sh
export PYTHONPATH=.
py=/private/tmp/lab-first/full-glass/env/bin/python
"$py" -B download.py
"$py" -B extract.py
```

For the optional checks, the [parent numeric extractor](../fetch.py) supplies the cached `../numeric/games` action prefixes. The audit download adds the raw JSONL ZIP, the public article, a pinned manifest and 394 compressed numeric timelines. The raw archive is verified by SHA-256. Replay identifiers are used transiently for the local source join. The archived outputs contain only anonymous prefixes and aggregates.

```sh
"$py" -B download.py --audit
"$py" -B provenance.py
"$py" -B align.py
```

I ran all commands in a separate scratch copy with checked input files and compared all seven generated outputs byte-for-byte. The primary JSONL SHA-256 is `34cd91236ab7ff52d981ad0cc70392eac0d5fe679a3982babc0a30a6913de55c`. The second extraction independently reads the original archive line by line and verifies all 340 anonymous rows against the Parquet extraction.

