# Handoffs on a longer rental application

The [completed comparison](results/qwen-rental/) includes training-seed results, replay costs, per-field error analysis and downloadable case-level scores.

This study compares demonstrations from one continuous model session with demonstrations from successive two-operation sessions on FormFactory's published rental application. Each session reads the applicant's supplied narrative and the current form. It must choose a real control and supply the actual value. The source includes free text, numbers, dates and a pet-ownership choice. Full-task grading uses each applicant's own reference row. [Original benchmark](https://github.com/formfactory-ai/formfactory) · [Authors' results and form statistics](https://formfactory-ai.github.io/)

## Design fixed before the main run

- **Cases.** Reserve the first four published case IDs for development. Rank the remaining 46 IDs with a fixed hash independent of outcomes, assigning 23 to matched collection and 23 to paired, held-out evaluation. Cases remain the statistical unit. The three training seeds and 19 reference fields per applicant do not create additional independent applicants.
- **Collection.** Use the same pinned Qwen3-4B-Instruct-2507 collector and form in both arms. A whole session sees its own prior operations. A relay contributor sees only the applicant's narrative, restored visible form and actions within its own session. End a segment after two proposed field operations, including unsuccessful attempts. Cap the episode at 30 field proposals. Record proposed operations, changed controls, checkpoint restorations, explicit submissions and incomplete attempts.
- **Post-training.** Start each fit from the same Qwen2.5-0.5B-Instruct checkpoint. Train separate LoRA adapters on the whole and reconstructed data with paired initialization seeds 7, 17 and 27. Match the number of field-operation examples per applicant and keep the outcomes of unsuccessful attempts. Log actual supervision and optimizer updates. Free-text values can differ in length across arms.
- **Evaluation.** Run the base student and fitted students independently from an empty form on the same 23 held-out cases. The primary metric is explicit submission with all scored fields correct. Separately report the fraction of exact fields per applicant and the original evaluator's field similarity. Keep incomplete attempts in the denominator, and distinguish a forced final snapshot from a model choosing to submit.
- **Interpretation.** Ten percentage points is an illustrative tolerance for a decline in full-task success. With only 23 held-out applicants, identical scores can still leave substantial uncertainty. When exact success has a floor, field-level measures can localize a failure. They cannot establish whole-task equivalence. This is a particularly favorable setting for handoffs since much of the work is visible in the form. It does not measure the cost to onboard human visitors or their willingness to participate.

The authors' comparison used multimodal agents and pixel-level actions across a suite of forms. The published GPT-4o episodic value score was 11.3 and the episodic click score was 0.9. Those are suite metrics under the authors' interface. This study has a text-accessible browser interface and a separate whole-application success rule. Its own untrained student is the relevant baseline. [FormFactory results, Table 2](https://formfactory-ai.github.io/)

## Reproduce locally

Install the pinned Playwright browser and the two local MLX checkpoints using the [flight study setup](../flight-handoff/#run-the-pretrained-model-comparison). From this directory run:

```sh
node --test *.test.cjs
../flight-handoff/.local/lm-venv/bin/python -m unittest discover -p 'test_*.py'
node study.cjs --dev
node study.cjs
```

The first run fetches the pinned B12 form, shared page layout, Bootstrap stylesheet, narratives and evaluator. The original reference rows are only loaded by the grading process. The 22-control form has 19 scored fields. Two upload controls and an optional reference have no targets in the published rental dataset. The benchmark's exact per-case score here requires all 19 values, with equivalent date, numeric and lease-term representations standardized. Raw evaluator similarity is also retained. [Original form](https://github.com/formfactory-ai/formfactory/blob/b7ef0d669d77d2afd41ff4d51ab31becbdeff30b/templates/B12.html) · [Original field evaluator](https://github.com/formfactory-ai/formfactory/blob/b7ef0d669d77d2afd41ff4d51ab31becbdeff30b/eval/evaluator.py)

The model first chooses a control from the visible form, then either selects a native option or generates up to 40 tokens of text from the applicant's narrative. The field-choice prompt includes previous operations available to that session. Value transcription uses the narrative and selected field only. Every two operations the relay starts in a fresh browser context, replays accepted native edits and verifies the restored field values. The handoff log and reference answers are withheld from the incoming model. Models and native UI controls run on the local machine.

The runner prints the directory holding its design, local examples, fitted adapters and scores. Repeating the command reuses finished cases and fits when the design fingerprint matches. Use `python3 export-study.py RUN_DIRECTORY OUTPUT_DIRECTORY` for a report and per-case numeric scores. The field-accuracy interval resamples applicants, averaging over the three specified fits for each applicant before resampling. It is conditional on those fits. The public export omits applicant narratives and entered values.
## Follow-up on repeated edits

The [pruning study](followup-design.md) uses the original 23 paired collection traces and six archived control adapters. The [frozen manifest](results/qwen-pruned/design.json) identifies the exact inputs and the 24 fresh synthetic evaluation cases. Each of the 26 evaluation and development reference rows was entered into Chromium and verified to submit with a 19/19 grade before model evaluation.

From this directory, with the original run under `.local/studies/main-06b452c018a75fcd`, use these commands:

```sh
node followup.cjs --lock
node followup.cjs --dev
node followup.cjs
python3 analyze-followup.py .local/followups/main-54f34227fb682f1b results/qwen-pruned
```

The main run resumes from completed adapters and applicant trajectories. The exact historical comparison requires the original local archive. Its trace and fit records include machine timings, which can differ when recollecting data on another machine. The original collection and training source is preserved at commit `55d769d`. The new applicant fixtures, verified reference answers, selection rule and analysis are versioned here.
