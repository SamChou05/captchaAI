# Do short rental briefs preserve worker accuracy?

This paired test gives a frozen Qwen3-4B worker each assigned field twice. One presentation contains the full applicant narrative. The other contains up to two excerpts selected by the published 30-source-word model, in their original order, separated by a visible ellipsis when the excerpts are disjoint. Each pair of controls shares one job display and each field receives its own stateless model call. The two presentations use the same applicants, field assignment, batch composition and greedy decoder. See the [frozen design](design.md) and [hashed inputs](lock.json).

The run covers 47 rental applicants, 940 job displays and 1,786 field predictions. Public FormFactory applicants constitute the primary cohort; the fictional applicants form a separate transfer cohort. The native browser attempts all 19 generated edits and submits the form in each condition. The report gives pair-correctness changes with applicant-level paired intervals, complete applications and disagreements between lexical evidence and actual correctness. A visible-word count includes field labels, menu options and any ellipsis. Model predictions on these displays leave human response time and comprehension unmeasured.

## Reproduction

The lock authenticates the upstream scraper, selector, native form, reference grader, model/tokenizer bytes, implementation, fixed order and actual full/brief job payloads. The CPU environment and MLX teacher environment come from the existing form and flight studies. Verify the lock and reserved-fixture tests from the repository root.

```sh
cd experiments/form-handoff/field-briefs/worker-study
node run.cjs --check
node --test run.test.cjs
../../../human-action-history/.local/venv/bin/python -m unittest test_inputs.py test_report.py
../../../flight-handoff/.local/lm-venv/bin/python -m unittest test_worker.py
```

Run the standalone study with `node run.cjs --run`. It verifies the scientific lock and reproduces the prepared jobs, evaluates the teacher and grades both conditions using the native form. Each batch receipt is saved atomically under `form-handoff/.local/brief-worker-study/<hash>/`. Rerunning reuses all completed matching batches and can repeat grading without additional inference.

On a workstation shared with the timed flight replication, the optional queue takes the actual live flight PID. From the same directory, run `python3 -u flight_gate.py --wait-pid "$flight_pid"` after setting `flight_pid` to that process. The queue records its executable and start time, waits for that process to exit and independently verifies the completed flight release. It then invokes the ordinary standalone worker. The original scheduled run used flight PID 19531. A successful queued run also attaches `results/coordination.json`, linking the flight outcome and verifier version to the SHA-256 of the brief study's aggregate export. The shared workstation's queue log lives under `form-handoff/.local/brief-worker-queue/`. A standalone run produces its scientific results directly.

The completed public export is `results/summary.json`. It contains aggregates only. The original and abbreviated narratives, answers, private prompt hashes, per-applicant records and native traces stay in ignored local storage.

## Pre-inference lock replacement

The initial implementation at commit `e697176` used lock `21c936033c3414ff` and included the workstation's optional queue and the external flight verifier. Lock `828f673811fa3b00` removes those two operational file hashes and records the standalone runner that passes grades directly to the scientific export. The earlier scheduled PID in the preregistration describes the shared workstation.

A field-by-field comparison of the two manifests verified identical protocol bytes, cohort IDs, model/tokenizer bytes, selector and decoder, batch specification, form schema, scoring dependencies and hashes of every actual job and routed excerpt. The full paired payload SHA-256 is `18d90e359208d64908788265be6f55068ac0eef3c0740af789764e4ecc89beea` under both locks. Each local run directory contained only the prepared jobs and excerpts when the replacement lock was verified. Model inference had yet to start.
