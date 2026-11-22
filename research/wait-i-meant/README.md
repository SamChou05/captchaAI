# Wait, I meant…

[Open the offline pilot](pilot/index.html) · [Pilot protocol](pilot/README.md) · [Model benchmark](bench/README.md) · [Simulator and assistant experiment](empirical/README.md) · [Human evidence](primary/evidence.md)

**Pause here.** The current edit-review task is solvable by a modern model. In a separate experiment, learning from 32 real corrections produced a better simulator and essentially the same downstream repair rate as a hand-written simulator. First-time human performance on the new pilot remains unmeasured.

## Does the brief decision challenge models?

In the pilot, someone asks to move just this Friday’s recurring check-in to noon. The assistant proposes moving this Friday and every later check-in. Tap **Wait**. Change the goal to “from this Friday onward” and the same draft calls for **Go ahead**. Only an explicit Go ahead approves a draft. An optional follow-up after Wait records the intended edit. Unsure, timeout and interruption each have separate outcomes. The pilot keeps data in memory and offers a voluntary local download. It includes an eight-second review window, with a separate 2.4-second metric from both goal display and draft reveal.

| Same 48 mock cases | Correct first decisions | Median time |
|---|---:|---:|
| Blinded Codex, actual phone screens | 48/48 | Unmeasured |
| Local Qwen3.5-9B, phone screens | 34/48 | 745 ms |
| Local Qwen3.5-9B, identical text | 42/48 | 287 ms |
| Hand-written rule for the 12 known templates | 48/48 | ~2 µs |
| First-time people on the pilot | Unmeasured | Unmeasured |

The Codex readers saw one variant per scene in four independent contexts. They correctly reversed their choice on all 24 pairs where the proposal stayed fixed and the goal or a contextual fact changed. The rule was written after inspecting the wording. Local model times are warmed inference measurements. The 48 cases comprise 12 independent scenarios. The pilot shows a complete pending draft, and its revision menu has two alternatives. The current evidence covers review of a revealed draft. The earliest point at which someone could interrupt a streaming edit remains open. [Raw decisions and model settings](bench/README.md)

## Does a small correction sample improve an assistant?

**Held-out tasks.** On SPLASH, a simulator fitted to 32 real comments predicted the first named field or operation more accurately than a hand-written mixture. Held-out loss fell from 2.062 to 1.922 nats over 506 contexts from 20 unseen databases. Separate assistants trained on simulated cues selected a complete query from 20 candidates. On 419 failed proposals with nonempty reference results, their execution recovery rates were **15.81% learned vs 15.83% hand-written**, a difference of −0.03 percentage points (95% database-bootstrap interval −0.67 to +0.67). These are averages across calibration draws and multiple comments per context. In an exploratory reanalysis, prioritizing a mentioned field missing from the proposal raised recovery to 17.70%. A simple simulator favoring additions reached 18.62% with that signal. Comments are written feedback compressed offline. Annotator identity is unavailable. [Study and controls](empirical/README.md) · [SPLASH](https://aclanthology.org/2020.acl-main.187/)

**Held-out people.** Reanalysis of 1,488 public assistant logs reproduced all 24 task-by-condition success rates. Of 13 reviewers who saw a weekday alarm with a Thursday exception first after a tutorial, nine completed the full sequence correctly. Their median workflow interval was 138 seconds, including model waits and ratings. For a policy deciding which of six familiar tasks to send to human review, calibration on eight people per arm yielded **54.79%** estimated sequence success on the 55 automatic and 56 review participants held out per split. An idealized reviewer assumption yielded **54.47%**. The difference ranged from −3.20 to +2.96 points across the central 95% of splits. This estimates a review-allocation decision under a fixed budget. The two public studies separately test new users and new task schemas. Joint transfer remains unmeasured. [Reanalysis](primary/evidence.md) · [CHI study](https://arxiv.org/html/2502.01390v1)

**Scale matters to interpretation.** The supplied reference trained its simulator on 268,636 conversations. In a 283-person writing study, its assistant won 57.3% ± 3.8 points against the role-play-trained assistant. This supports testing downstream outcomes independently of simulator fit. The brief correction experiment operates with a different task, feedback format, training method and sample size. [Suh et al.](https://arxiv.org/html/2605.09808v1)

## What requires consenting people

The outstanding measurements are first-ever accuracy, total time including goal reading, explicit uncertainty and false approvals on these same screens. A separate question is whether tapping the field to fix helps an assistant complete an unseen task. A useful comparison would give otherwise identical assistants either a generic Wait or a field-specific correction, hold out both people and task families, and score the final state including unintended changes. The current pilot supports a local feasibility session. Its voluntary exports cover completed sessions, and any shared collection needs explicit recipient and retention terms. Work stopped before collecting responses.

Each subfolder documents its exact source, scope, commands and limitations. The archive includes the offline HTML, authored cases, model outputs, scripts, aggregate human results and licensed numeric features. It excludes third-party model weights, screenshots reproducible from the app, public participant text and databases.
