# Does the human advantage in interactive reasoning fit in one tap?

**A level-clear check on the unmodified opening board would reject every one of the 144 eventual human winners after one or three actions.** A short move could still help forecast how hard a game is for other people. We’re testing that separately against automated playtesters on a different human cohort.

[ARC Prize](https://arcprize.org/blog/arc-agi-3-human-dataset) uses human action efficiency to grade AI agents on unfamiliar games. A lab has a concrete reason to collect human play. The official human study allowed 90-minute sessions, with a first run per environment. [Liu et al.](https://arxiv.org/abs/2610.34523) later released 144 successful human runs from 64 people and 250 agent runs on the 25 public demo games. We counted first-level completions from that release at progressively longer action budgets. People explored while thinking aloud after instructions and interface training.

| Budget per run | Selected human runs clearing level 1 | Human rate weighting games equally | Direct Astra max, games cleared | Direct Opus 5 high, games cleared |
|---|---:|---:|---:|---:|
| 1 action | 0/144 | 0% | 0/25 | 0/25 |
| 3 actions | 0/144 | 0% | 0/25 | 1/25 |
| 8 actions | 3/144 | 2.4% | 5/25 | 4/25 |
| 16 actions | 17/144 | 12.3% | 16/25 | 9/25 |
| 32 actions | 68/144 | 48.5% | 24/25 | 16/25 |
| 64 actions | 107/144 | 74.6% | 24/25 | 21/25 |

Every agent configuration contributes one run per game. [All ten configurations, per-game counts and game-bootstrap intervals](horizons.json). Agent names are labels from the public study. At 16 actions the human-minus-Astra gap was −51.7 percentage points [−68.7, −34.7] across these games. The public demos may have been seen during training or harness development. The comparison is retrospective, conditional on selected successful humans, the particular agents, and their interfaces. It says little about private unseen benchmarks, equal wall-clock play, or a deliberately designed one-move state.

The median logged elapsed time to a first input was 6.75 seconds. To three inputs it was 9.72 seconds and to sixteen 24.73 seconds. Twenty-six of 144 first inputs arrived within three seconds. The clock comes from the recorded server-relative timeline. It includes exploration and speaking. The human cohort excludes people who failed to finish the game. Browser first-attempt ease, time, refusals and skips under an explicit short prompt remain open. The published canonical first input differs from the observed one for one run, increasing to four runs within 16 inputs. We use canonical level action counts for scores and observed input times for elapsed time. A winning final click after a minute of play tells us little about what a stranger would do when dropped into that state.

### Source and reproduction

[Research plan](plan.md). The [public action dataset](https://huggingface.co/datasets/hellohawaii/ARC3-human-think-aloud/tree/39166afb488d06fe34d19b1ea3c47928ba506c66) by Shuzhi Liu, Archana Warrier, Dat Nguyen, Chengqi Zheng, Kevin Ellis and Yewen Pu (2026) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party assets retain their respective terms. The compact extract keeps numeric action prefixes, rounded relative times, level-one counts, anonymous participant index, agent labels and game codes. It omits boards, speech, transcripts, reasoning strings and wall-clock timestamps. These are public demo traces only. No benchmark API calls or submissions.

```sh
# Compact replay with NumPy
python3 -B horizons.py > /tmp/arc-horizons.json
cmp horizons.json /tmp/arc-horizons.json
# Optional full extraction with requests, verified against the pinned release manifest
python3 -B fetch.py /tmp/arc-numeric
python3 -B horizons.py --extract /tmp/arc-numeric --data /tmp/arc-prefixes.jsonl.gz > /tmp/arc-horizons.json
```

The next experiment tests how much one or three first actions help predict an independent group's median first-level effort and success within 16 inputs, holding out whole games. The original first-run cohort includes failures. Version and coverage checks are in progress. Forecasting efficiency would be an evaluation use. A policy improvement would require a separate experiment.
