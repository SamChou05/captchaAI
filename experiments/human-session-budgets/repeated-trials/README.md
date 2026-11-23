# How much faster is a worker’s second attempt?

**Workers took about one second less to make their first pointer or keyboard input on the second trial than on the first.** Across 309 matched trials within submitted assignments, the mean difference was 1.08 seconds and the median difference was 0.72 seconds. With equal weight per task, the estimated reduction was 1.07 seconds (95% bootstrap interval 0.61–1.61). All seven task means fell, with changes ranging from 0.26 seconds on date selection to 2.19 seconds on email inbox tasks. [Paired results](results.json)

| Outcome | First recorded trial | Second recorded trial | Fifth recorded trial |
|---|---:|---:|---:|
| Median time to first pointer or keyboard input | 3.88 s | 2.97 s | 2.84 s |
| Median time to first grouped action | 3.68 s | 2.61 s | 2.30 s |
| Median time to two grouped actions, when at least two were observed | 5.86 s | 4.65 s | 4.66 s |
| Full task reward | 214/330 | 246/330 | 249/326 |
| Ready for first handoff or smaller task finished within five seconds | 125/324 | 182/322 | 186/320 |

The medians compare available observations at each trial. The primary result uses a within-assignment difference, which accounts for the fact that some measurements were available at only one of the trial positions. The grouped-action measure includes scroll. The primary measure requires a capture-phase mousedown, click, or keydown and guards against interpreting an automatic opening scroll as a deliberate input. [Frozen definitions and sampling plan](design.md)

Five-second readiness increased by 17.6 percentage points on matched trials after weighting tasks equally (95% interval 10.3–25.4). Among the 282 assignments with two grouped actions observed on both trials, the second pair of actions finished 1.47 seconds sooner on average after task balancing (0.93–2.12). First input on trial five came 1.41 seconds sooner than on trial one (0.93–1.95). Even among the 167 matched first and second trials with full reward and measured input at both positions, first input came 1.01 seconds sooner after task balancing. These are observed changes across attempts with new instructions; the clock starts after pressing START. [Trial-level distributions and sensitivity analyses](results.json)

The archive sample contained 336 new assignments across seven task types, 48 per task, selected without regard to which trial files existed. There were no shared assignment IDs with the two earlier timing studies. We recovered 330 trial-one, 330 trial-two and 326 trial-five files. A missing timing measure could reflect an empty log or no captured input. Binary outcomes retain every selected assignment through bounds. Across all 336 assignments, the pooled readiness change ranged from +13.4 to +21.1 points under the least and most favorable assignments to missing values. All 162 alternate compressed references for selected trial files were Git symlinks to identical recording content. The released archive includes work submitted under a success quota. These outcomes cannot identify visitors who abandoned an assignment, and the same person may have held more than one assignment. [Sample lock](sample-lock.json)

The acquisition code confirms what the numbering means. Each episode resets the elapsed-time clock and increments the same counter on success or failure. The recorder attaches the counter to the answer field. The export script retains that suffix and the assignment ID. Consequently, trial two follows trial one within the recorded assignment. The worker may already have previewed the task or practiced it elsewhere. A fresh visitor handed another person’s half-finished screen faces a different situation, and a publisher may show instructions or load the widget before the clock would start. Measuring that cost requires actual independent arrivals at the same checkpoints. [Stanford’s Mechanical Turk client](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/turk-www/core/core.js#L630-L687) · [Assignment exporter](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/turk-api/parse-turk-results.py#L22-L46)

## Reproduce

From this directory, run the following with Python 3. Public source records and pseudonymous assignment filenames stay in ignored storage. The published outputs contain aggregates.

```sh
python3 study_trials.py lock
python3 -m unittest discover
python3 study_trials.py analyze
```
