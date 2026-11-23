# Can a human visitor finish two browser actions in five seconds?

**Five seconds covered 799 of 880 recorded chunks (90.8%). It covered every chunk of only 187 of the 255 multivisit attempts (73.3%).** Splitting the same attempts raised the share that could fit from 32.9% in a single visit to 73.3% under ideal handoffs. Giving each incoming visitor two seconds to orient after a handoff brought coverage down to 61.2%. These estimates use timing recorded from one uninterrupted human per attempt. Reorientation, website abandonment, and success after a real person takes over still require a visitor experiment.

The analysis uses a fixed sample of 491 Mechanical Turk demonstrations from 55 named MiniWoB++ tasks. Of 479 scorable recordings, 255 contained at least three grouped browser actions, which required more than one visit under the fixed two-action rule. These 255 attempts covered 38 named tasks, included 21 attempts with less than full reward, and supplied all results in the table. The median uncut span was 6.51 seconds, the median chunk was 1.78 seconds, and the median number of handoffs was one. [Source archive](https://github.com/stanfordnlp/miniwob-plusplus-demos/tree/6506e1a444f32af99c487bd59be5b925476d9108) · [Sampling lock](sample-lock.json)

| Seconds per visit | Chunks fitting, out of 880 | Uncut attempts fitting, out of 255 | All chunks fit, out of 255 | All chunks fit with 2 s per handoff | All chunks fit with 4 s per handoff |
|---:|---:|---:|---:|---:|---:|
| 3 | 647 | 22 | 91 | 28 | 0 |
| 5 | 799 | 84 | 187 | 156 | 45 |
| 10 | 874 | 186 | 249 | 243 | 233 |
| 15 | 880 | 228 | 255 | 255 | 255 |

The five-second margin varied by workflow. With no assumed overhead, at least one recording fit in 37 of 38 task types. Every recording fit in 13 of 38. Giving each named task and then each recording equal weight, the estimated share of entire attempts fitting was 74.7% (95% two-stage bootstrap interval 64.4%–84.0%). An additional sensitivity analysis pooling related task variants into 26 broader families gave 77.1% (65.4%–87.2%). The full-reward subgroup had 180/234 attempts fit in five-second chunks, compared with 7/21 among the other outcomes. The archived sample heavily favors successful demonstrations. [Aggregate results and per-task counts](results.json)

**The first visit and the time to reorient matter.** The median first observed input came 1.44 seconds after episode start, and the median first chunk consumed 3.28 seconds. Later chunks had a median of 1.27 seconds. Fifty-five attempts already exceeded five seconds on the first chunk. Among the other 200, the median slack on the slowest later chunk was 3.24 seconds, including negative slack for episodes that exceeded the cap without overhead. Across the 97 traces with at least six actions, 8 fit uncut, 64 fit with ideal cuts, 48 fit with two seconds of reorientation and 3 fit with four. Any positive overhead increases total human labor on a matched successful path. A product could still benefit by fitting work into visits people would otherwise decline. [Timing and modeled scenarios](results.json)

## What was timed

Stanford identifies the four dated Turk collections as Mechanical Turk data. The experiment required assignment-style names, selected at most one recording per assignment per task, capped each task at ten assignments, and kept failed attempts. Starting with 16,729 files in the four collections, the frame excluded 157 login or password task files, 179 files lacking the specified filename evidence, and 2,358 duplicate records. The resulting pool contained 14,035 unique eligible files. Task names such as “auto” did not decide whether an actor was human. Four sampled files had no states and eight had an internal task name that differed from their directory. Including the latter by their directory changes the five-second whole-trace coverage from 187/255 to 188/263. Global worker identities and impacts of repository selection are unknown. [Frozen protocol](design.md) · [Stanford paper](https://nlp.stanford.edu/pubs/liu2018reinforcement.pdf)

Elapsed time starts at the browser episode clock and ends at the last recorded event. We counted clicks or incomplete pointer gestures, contiguous typing runs, navigation keys and scroll bursts. We kept the initial delay, unbroken gaps and final observed tail and checked that chunk durations add back to recorded time. Typed characters in one run stay with the same visitor. These action definitions differ from the field-level macros used in the model studies. The recorder offers no universal timestamp for the terminal reward after the final input. Delayed rendering, idle time after the last recorded event and waiting for another visitor can make a real handoff slower. This sample mostly comprises short benchmark tasks. [Recorder code](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/html/core/record.js) · [Environment clock](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/html/core/core.js)

## Reproduce

Run these commands from this directory with Python 3. The first analysis downloads the pinned public records into ignored local storage, verifies the Git blob IDs, and writes only aggregate output. The lock command checks the sample commitment without scoring recordings.

```sh
python3 study.py lock
python3 -m unittest discover
python3 study.py analyze
```
