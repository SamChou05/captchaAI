# Do short rental briefs preserve worker accuracy?

This paired test gives a frozen Qwen3-4B worker each assigned field twice. One presentation contains the full applicant narrative. The other contains up to two excerpts selected by the published 30-source-word model, in their original order, separated by a visible ellipsis when the excerpts are disjoint. Each pair of controls shares one job display and each field receives its own stateless model call. The two presentations use the same applicants, field assignment, batch composition and greedy decoder. See the [frozen design](design.md) and [hashed inputs](lock.json).

The run covers 47 rental applicants, 940 job displays and 1,786 field predictions. Public FormFactory applicants constitute the primary cohort; the fictional applicants form a separate transfer cohort. The native browser attempts all 19 generated edits and attempts a submit in each condition. The report gives pair-correctness changes with applicant-level paired intervals, complete applications and disagreements between lexical evidence and actual correctness. A visible-word count includes field labels, menu options and any ellipsis. Model predictions on these displays leave human response time and comprehension unmeasured.

## Reproduction

The lock authenticates the upstream scraper, selector, native form, reference grader, model/tokenizer bytes, implementation, fixed order and actual full/brief job payloads. The CPU environment and MLX teacher environment come from the existing form and flight studies. Verify the lock and reserved-fixture tests from the repository root.

```sh
cd experiments/form-handoff/field-briefs/worker-study
node run.cjs --check
node --test run.test.cjs
../../../human-action-history/.local/venv/bin/python -m unittest test_inputs.py test_report.py
../../../flight-handoff/.local/lm-venv/bin/python -m unittest test_worker.py
```

The flight-gated queue can be restarted with `python3 -u flight_gate.py` in the same directory. It prevents duplicate queue runners, waits for the timed flight PID to exit, and verifies the complete locked flight release before loading any teacher. The repository's `form-handoff/.local/brief-worker-queue/queue.log` tracks the active run. Recordings and outputs from each batch are saved atomically under `form-handoff/.local/brief-worker-study/<hash>/`. Restarting the queue reuses complete matching batches. Grading can be repeated without fresh model inference once all batches are saved.

The completed public export is `results/summary.json`. It contains aggregates only. The original and abbreviated narratives, answers, private prompt hashes, per-applicant records and native traces stay in ignored local storage.
