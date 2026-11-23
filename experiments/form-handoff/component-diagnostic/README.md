# Rental-form schedule and value interventions

This diagnostic uses the frozen original Qwen2.5-0.5B expert-trained students and their 24 previously graded synthetic cases. The public DOM order supplies a complete schedule. A privileged reference supplies correct field values in two of the four conditions. The separately trained assigned-field students can enter the same design after their original score release. See the [protocol](design.md).

From the repository root, run the tests and verify the primary source manifest on CPU.

```sh
node --test experiments/form-handoff/component-diagnostic/*.test.cjs
(cd experiments/form-handoff/component-diagnostic && ../../flight-handoff/.local/lm-venv/bin/python -m unittest test_worker.py)
node experiments/form-handoff/component-diagnostic/run.cjs --check expert
```

The original model files, adapter files, native traces and public free/free score release must be present. The CPU check authenticates the inputs and reruns the official grader on the stored original submissions. For the expert group, 1,262 of 1,368 needed original value decisions have a unique cached generated string. At intervention time the worker compares both complete value prompts and their token IDs before reusing each answer. The remaining 106 requests use real greedy generation. Every learned schedule call in the corrected-values branch runs on the altered native state and action history.

The model-backed run uses the repository's existing local MLX environment.

```sh
node experiments/form-handoff/component-diagnostic/run.cjs --run expert
```

After the assigned-field study exports all its own scores and fits, materialize that group's input lock before running its interventions.

```sh
cd experiments/form-handoff/component-diagnostic
node run.cjs --lock assigned > lock-assigned.json.tmp && mv lock-assigned.json.tmp lock-assigned.json
node run.cjs --check assigned
node run.cjs --run assigned
```

The runner writes compact outputs under `results/` and private resumable traces under the form study's ignored `.local/` directory. Each group shares a single deterministic DOM-order/reference-value ceiling. Reports separate native valid submissions explicitly requested by the policy from the form capture click performed on budget exhaustion.
