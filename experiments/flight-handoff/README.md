# Flight-search handoff experiment

Can a model trained on short contributions from different people complete the original flight-search task from a blank form? The unit of evaluation is one **whole, unseen trip request**. A second question is how much it costs to achieve that performance.

## Why this workflow

The public `flight.Alaska-auto` environment is an offline flight search. Its trip card specifies cities, travel dates, number of passengers, cabin and trip type. The original site has airport autocomplete, a calendar and expandable settings. The paper describes a typical episode as at least 11 actions. In Figure 4, the authors report mean test rewards of −1.00 for behavioral cloning followed by RL and +0.86 for workflow-guided exploration (WGE), both with ten demonstrations. This compares **training algorithms**. Establishing the effect of changing the **collection method** requires a new comparison. [Liu et al., §6.3.3 and Figure 4](https://nlp.stanford.edu/pubs/liu2018reinforcement.pdf)

The unchanged grader gives −1 for a submitted form missing required fields and otherwise awards the fraction of expected fields that match. Record exact completion separately as raw reward equal to 1. A missing field, timeout, or wrong itinerary counts as a failed episode for exact completion. [Authors’ environment](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/html/flight/Alaska-auto/wrapper.html) · [Grader](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/third-party/miniwob-sandbox/html/flight/flight-common/wrapper.js)

## Reproduce the preflight

Run these commands from this directory with Node.js 18 or newer, npm, Git, and Python 3.8 or newer. `.local` holds external code and recordings and is excluded from Git. The reference audit uses Python's standard library. npm installs the pinned Playwright version and its CLI installs the matching Chromium browser. Existing installations can be selected with `PLAYWRIGHT_MODULE` and `CHROMIUM_EXECUTABLE`.

```sh
npm ci
npx playwright install chromium
python3 reference.py
git clone --no-checkout https://github.com/stanfordnlp/wge.git .local/wge
npm test
npm run smoke
```

For an unrecorded practice session, run `node smoke.cjs --preview` and open the [original flight form](http://127.0.0.1:8801/flight/Alaska-auto/wrapper.html). Click the form's start cover to begin. This local preview uses the original simulated backend.

The audit checks the pinned Git blob IDs of the ten recordings in the authors’ default demonstration folder. All ten stored full reward. Their first-to-last event durations span roughly 22–30 seconds, with 10–15 recorded browser clicks per trajectory. Recorder events, clicks and agent actions count different things. `python3 reference.py --offline` repeats the local audit. [Original demonstration files](https://github.com/stanfordnlp/miniwob-plusplus-demos/tree/6506e1a444f32af99c487bd59be5b925476d9108/2017-10-16_second-turk/flight.Alaska-auto) · [Training data configuration](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/configs/default-base.txt)

The smoke test serves the pinned authors’ source from Git on loopback, exercises its controls in fresh browser sessions, and reads the benchmark's raw reward. A complete one-way search and a complete return search each scored 1. Changing just the passenger count scored 5/6. Submitting a blank form scored −1. These scripted cases check measurement and stay out of the evaluation set.

The original training stack specifies PyTorch 0.1.12 and Selenium. Running the browser check does not train DOMNET or reproduce its learned policy. Keep a historical WGE rerun and a study using a current base model separately labeled. [Authors’ training setup](https://github.com/stanfordnlp/wge/tree/bed526657a62a64a163f80deb4a8627cb63871a3#setup)

`python3 archive.py` reads seven public training logs with evaluation metadata, the default recording folder and a ten-demo cap. Each run recorded seven usable demonstrations. At the checkpoint selected by training reward, two of the four WGE jobs recorded mean test rewards of +0.846 and +0.855 over 500 episodes. The other two recorded −1. All four jobs ultimately had a failed job status. The archive covers different code revisions and training budgets and does not identify the runs behind Figure 4. These logs give a reason to check variability across training seeds in the new comparison. [Archived run](https://worksheets.codalab.org/rest/bundles/0xb9a9e17128e54ba1b042c56c75fe9c38/contents/blob/data/experiments/0_unnamed/metadata.txt) · [Checkpoint selection](https://github.com/stanfordnlp/wge/blob/bed526657a62a64a163f80deb4a8627cb63871a3/wge/training_run.py#L237-L288)

## Run the pretrained-model comparison

The [completed flight study](results/qwen-flight/) includes the two synthetic training datasets, exact scores for each held-out trip, and an analysis of which fields the trained models missed.

The model study uses local Apple Silicon MLX, Python 3.12 and the browser setup above. Install the two pinned model snapshots once. Subsequent collection, training and evaluation run locally.

```sh
python3.12 -m venv .local/lm-venv
.local/lm-venv/bin/python -m pip install -r language-requirements.txt
.local/lm-venv/bin/python language.py --role teacher --download-only
.local/lm-venv/bin/python language.py --role student --download-only
npm run model-study -- --dev
npm run model-study
```

- **Collection.** For each of 48 matched synthetic trips (41001–41048), the same frozen Qwen3-4B-Instruct-2507 collector operates the real form twice. The single-session collector sees the full action history. The relay uses a new context every two field-level actions. Each session receives the trip, current visible form, and actions taken within that session. Each inference is a fresh forward pass over exactly that prompt; model weights are shared and conversations and inference caches are isolated. The same underlying browser carries the work across sessions. The contributor can enter a city or date through a UI macro. It chooses which operation to perform. Timeout, no-progress loops and exhausted action budgets remain in the denominator. A fresh browser replays each collected sequence and checks its intermediate states and submitted grade.
- **Post-training.** Fit a whole-run adapter and a joined-relay adapter on separate fresh loads of the frozen 4-bit Qwen2.5-0.5B-Instruct student. A training example consists of the goal, form observation, preceding actions and next action. For each trip retain equal numbers of action targets in both arms, selecting by a fixed hash independent of reward. Both arms include unsuccessful prefixes. The loss is cross-entropy over 11 possible next-action tokens, with no loss on prompt text. Apply rank-8 LoRA to the query and value projections of the last four layers, train with AdamW at 0.0001 for three passes in batches of four, and repeat with paired seeds 7, 17 and 27.
- **Evaluation.** The base student and six adapters each attempt the same 72 unseen complete trips (51001–51072) from the blank browser, with a 12-action budget and the original grader. Score exact completion first. The three training seeds reuse the same trips. Report their results separately. Collection efficiency uses replayable exact traces per attempt and model decisions per usable trace. It does not measure visitor participation, website cost or human labor.
- **Interpretation.** Use ten percentage points as an illustrative acceptable drop in exact completion on this workflow. The exporter computes a one-sided simultaneous 95% lower bound for relay minus whole for each trained pair using exact binomial bounds on the two discordant outcomes and a Bonferroni correction across the three pairs. A close observed score can warrant more testing even when the interval is too wide for this margin. Compare with the base student to check whether training on whole demonstrations worked in the first place.

The runner prints its output directory under `.local/model-study/`. Restart the same command after interruption to reuse completed trips and fits. A change to the browser, inference worker, stitching code or study runner uses a separate run directory. Each directory contains the design, per-trip decisions and states, replay audits, balanced training labels, adapter weights and aggregate scores. To export shareable synthetic examples, per-trip evaluation results and the paired analysis, run `python3 export-study.py RUN_DIRECTORY OUTPUT_DIRECTORY`.

## Local simulation with scripted contributors

Run `node --test policy.test.cjs stitch.test.cjs`, then `node simulate.cjs --dev` for a small integration check. Run `node simulate.cjs` for the comparison. These commands use the same pinned checkout and browser dependencies as the smoke test. All browser traffic stays on loopback. The simulation trains a small decision tree on the CPU.

The main run uses 32 matched trip requests for collection (seeds 101–132) and 48 new requests for evaluation (23001–23048). Development seeds are separate. The runner rejects duplicate requests and checks that the four policies see the same test goals. Every policy has a 20-action limit. A budget failure counts as inexact with a study score of −1 and a null original reward in the raw log.

- **Solo:** one scripted contributor chooses actions through submission. Three contributor styles prioritize the fields in different orders.
- **Relay:** a fresh contributor with a different style takes over every two actions, sees the public trip card and the current form, and chooses its own actions. The browser session stays alive. Each segment records its entry and exit state. Segments arrive in reverse order; reconstruction checks the trip, sequence, and state continuity before training.
- **Training:** fit one tree on the solo data, one on the joined relay data, and one on the same relay actions with history reset at each segment. Include partial and failed demonstrations in all arms. With no examples the fixed baseline submits immediately. The trees can use seven comparisons between the visible goal and form, plus the previous chosen action. On an unseen trip each model selects its own actions from the initial form through submission.

The model selects actions at the field level. For example, the model decides to set the departure city and the browser adapter types the city from the trip card and chooses a visible autocomplete suggestion. This measures selecting and ordering operations with a task-specific interface. It does not measure learning to find pixels, type individual keys, resolve hidden airport intent, or interpret a stranger's instructions. The scripts have no fatigue, private memory, or onboarding time. A real collection study must measure those costs.

Full traces, including the segment boundaries, and a per-trip evaluation log are written under `.local/simulation-main/`. Development runs use `.local/simulation-development/`.

In the scripted run, the 32 solo and 32 relay trajectories each contained 202 actions and had 30 exact submissions. The relay passed the form between scripts 76 times. On the 48 unseen trips, the solo-trained and relay-trained trees both succeeded on the same 40. All eight shared failures involved an ambiguous Portland airport suggestion. The history-reset tree succeeded on 3/48 and the empty-data baseline on 0/48. These figures describe scripted contributors and the tree learner. [Machine-readable summary](scripted-result.json)

## Human comparison protocol

1. **Calibrate on development cases.** Freeze the base model, browser observation and action interface, validation rule, and training recipe. Measure the base model, then train it on complete demonstrations. Confirm there is measurable headroom and that whole demonstrations improve the chosen learner. For an exact historical rerun use the original WGE code, assets, configs and evaluation rule. A modern learner using this environment is a new experiment. Historical scores alone don't establish present-day headroom.
2. **Collect two fresh arms.** Randomly allocate consenting contributors from the same pool to solo or relay, balancing experience. Both arms get matched trip requests, the same UI, full goal, action tools and active-time allowance. In solo, the person stays to submission. In relay, save the original browser and application state at a predeclared action boundary and resume with another person. Give both arms the same access to prior visible actions. Log participant changes, time spent regaining context, waits and revisions. Keep missed and abandoned trials in the accounting. The published solo recordings serve as calibration; historical workers and today's visitors are different populations.
3. **Verify each handoff.** Record the original goal, visible screen/DOM before each action, the actual action and its parameters, and the resulting state. Verify continuity across each handoff and replay from the initial state under the original grader. Give the same reference demonstrations to both arms if reference paths were used to make checkpoints. The evaluation agent must choose its own steps; remove checkpoint labels, reference actions, answer keys and visitor instructions from its inputs. A new person cutting a stored solo recording into pieces does not constitute a relay observation.
4. **Change one thing per comparison.** Train separate copies of the frozen model with the same optimizer, updates, token budget, environment interaction budget (if using RL), and predeclared dataset acceptance rules. Compare base, fresh solo data, and fresh joined relay data. Include a control that trains on the **same relay actions** with history reset at segment boundaries. If the learner only observes the current screen or discards episode boundaries, first verify that this control really changes its inputs. Match training volume for the learning comparison and measure costs separately for the economic comparison.
5. **Evaluate blind.** Start every policy at the initial screen on the same held-out trip requests with the original grader, timeout and action budget. Split by complete trip and check uniqueness of actual instructions across training, development and evaluation, including the public references. Keep instructors, checkpoint seeds and test data out of training and model selection. Report paired differences on full-task success, mean raw reward, and uncertainty over held-out trips and independent training runs. Set the number of cases and the acceptable loss versus solo before inspecting test outcomes. Ten reference trajectories are a setup check, not a powered equivalence trial.
6. **Account for the actual product.** Report cost per replayable successful trajectory and full-task performance at a matched collection budget. Include failed visits, reorientation, publisher compensation, checkpoint creation, and validation. This single-screen-family study is a short first pilot. A separate, longer multi-application workflow would test how well the result transfers.

Fresh human relay and solo collection and training on those new human demonstrations require separate runs.
