# Short briefs reduced rental field-pair accuracy

November 23, 2026

With the released 30-source-word selector, the median public job display shrank from **137 to 29 words**. The same Qwen3-4B worker filled both assigned fields correctly on **139/207 brief jobs (67.1%)**, down from **166/207 full-narrative jobs (80.2%)**. The loss grew when the narrative format changed. Across the four fictional writing formats, accuracy fell from **79.2% to 48.1%**.

| Cohort | Two-field jobs | Both correct with full text | Both correct with brief | Brief minus full, paired 95% interval | Median visible words, full → brief | Exact native applications, full → brief |
|---|---:|---:|---:|---:|---:|---:|
| Public benchmark, primary | 207 | 166 (80.2%) | 139 (67.1%) | −13.0 percentage points [−19.8, −5.8] | 137 → 29 | 2/23 → 2/23 |
| Fictional applicants, four layouts | 216 | 171 (79.2%) | 104 (48.1%) | −31.0 percentage points [−35.7, −25.5] | 105 → 31.5 | 2/24 → 0/24 |

Each applicant contributed nine field pairs. Intervals resample whole applicants within each cohort. The singleton comments job was counted separately. Visible words include source text, labels, menu options and the separator when two excerpts were displayed. The worker made one stateless value prediction per field, and each arm submitted all 19 generated values on a real native form. All 94 submissions passed browser validation. Exactly one public applicant was fully correct in both arms. Each arm also had one distinct fully correct applicant.

**Where the brief lost answers.** On public applicants, the full narrative alone yielded a correct pair on 38 jobs and the brief alone succeeded on 11. The largest public decline was income plus employment tenure (22/23 → 12/23), followed by employer plus job title (20/23 → 13/23). On fictional applicants, the full text alone succeeded on 80 jobs and the brief alone on 13. Employer and job title fell from 19/24 to 2/24, and income and tenure fell from 22/24 to 5/24. State and ZIP moved in the opposite direction, from 11/24 to 21/24. Across all 19 fields, correctness fell from 385/437 to 353/437 on public cases and from 411/456 to 302/456 on fictional cases. [All field, pair and layout counts](summary.json)

**What lexical availability missed.** Among public briefs, the evidence matcher marked both values as supported in 41 jobs where the worker got the pair wrong. In 21 other jobs, the worker got both values right despite missing a qualifying match for one or both. Fictional briefs had 29 and 18 such disagreements, respectively. The original lexical score therefore cannot stand in for actual worker accuracy.

These measurements show a cost to applying the same shortening rule to every rental job on this model and these reused cohorts. They also identify fields where shortening helped or preserved accuracy. Human reading time, willingness to participate, training value of the resulting demonstrations, and results for other selectors remain open questions.

## Verification

The trial issued 1,786 field predictions in 314 batches with matched assignment order and batch membership. Full and brief inference took 496 and 254 seconds respectively on the same local machine. These are model runtimes. A separate CPU audit checked the sealed job and excerpt bytes, recomputed all 940 displayed panels and every prompt-token fingerprint, regraded all 94 applications by replaying every edit on fresh forms, and independently reproduced both paired intervals. The verifier loads only the tokenizer. From this directory, run `../../../../flight-handoff/.local/lm-venv/bin/python verify.py`. [Input protocol](../design.md) · [Verification code](verify.py) · [Queue receipt](coordination.json)
