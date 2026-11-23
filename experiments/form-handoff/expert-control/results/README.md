# Perfect rental demonstrations improved field accuracy, but every student missed full completion

The answer-key-assisted teacher completed **23/23 training applications**, with all 437 fields correct after native submission and independent replay. Students trained on those demonstrations got **71.1%–72.4% of fields exactly right** on 24 held-out applicants, up from 8.8% for the base model. **Each of the three students completed 0/24 applications exactly.** This control establishes that the form can be solved and that the student learned much of the workflow. It leaves the comparison of whole and relay collection unresolved on full-task success. [Teacher report](teacher.json) · [Student results](summary.json)

| Student | Exact applications / 24 | Correct fields / 456 | Explicit submits / 24 | Accepted explicit submits / 24 | Hit 30-proposal cap / 24 | Edits changing a control |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0 | 40 (8.8%) | 0 | 0 | 24 | 39 |
| Expert-trained, seed 7 | 0 | 324 (71.1%) | 21 | 17 | 3 | 406 |
| Expert-trained, seed 17 | 0 | 330 (72.4%) | 22 | 17 | 2 | 431 |
| Expert-trained, seed 27 | 0 | 326 (71.5%) | 20 | 18 | 4 | 421 |

All **63 explicit student submissions had nonempty values in all 19 tracked controls**. The browser accepted 52 of them, and the best two cases reached 17/19 exact fields. Choosing the wrong value persisted even when the student recognized the end of the form. Across the three fits, preferred area was correct on 32/72 episodes, additional comments on 34/72, and monthly income on 36/72. On **28 of the 36 income errors**, the entered value equaled that applicant's maximum monthly rent. Nine student episodes exhausted the action budget. A terminal snapshot captured at the cap does not count as an explicit policy submission. [Per-case and per-field scores](scores.jsonl.gz)

The unit of evaluation is an applicant. All four policies faced the **same 24 synthetic applicants**, reused from the rental follow-up and disjoint from the 23 training applicants. Pooling the three student fits as 72 independent applicants would overstate precision. Field accuracy improved **62.9 percentage points** over base after averaging the matched fits (95% applicant bootstrap interval within the four prose templates, **56.7 to 67.7 points**, conditional on those fits). Zero exact successes on both sides cannot establish equivalence. [Frozen protocol](../design.md) · [Paired estimates](summary.json)

The teacher read the original published references and followed the form's field order. Of 437 reference values, 48 did not occur literally in the original training narratives. The teacher's perfect score shows what the interface and grader permit with privileged information. The student used only the narrative, visible state and action history during evaluation. Each Qwen2.5-0.5B LoRA fit trained for three epochs on 583 slots drawn from 450 distinct expert action positions, with 438 optimizer updates. Demonstration correctness, coverage and field order changed together. [Training provenance](../design.json)

## Reproduce

After preparing the local browser and model dependencies described in the rental study, run from the repository root. The exporter verifies the locked design and training-label hash. An independent check also regraded the 96 final browser predictions and reconciled the field scores, submission flags and edit counts with the compact export. [Rental setup](../../README.md)

```sh
node experiments/form-handoff/expert-control/control.cjs --collect
node experiments/form-handoff/expert-control/control.cjs --students
python3 experiments/form-handoff/expert-control/export.py --out experiments/form-handoff/expert-control/results
```
