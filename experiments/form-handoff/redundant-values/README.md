# Three collectors recovered one additional correct value, and voting missed it

The assigned-field collector produced **380/437 correct fields and one fully correct application out of 23**. Giving each field one vote from each collection source changed **zero field grades**. Even an answer-key selector choosing the best available source value recovered just **one additional field**. It completed the same single application. [Native results](summary.json)

| Collection or assembly | Correct fields / 437 | Browser-accepted explicit submits / 23 | All 19 correct and submitted / 23 |
|---|---:|---:|---:|
| Whole-session source | 233 | 8 | 1 |
| Two-action relay source | 260 | 9 | 1 |
| Assigned-field source | 380 | 23 | 1 |
| Vote across all three | 380 | 23 | 1 |
| Vote without whole | 380 | 23 | 1 |
| Vote without relay | 380 | 23 | 1 |
| Vote without assigned | 273 | 23 | 1 |
| Answer-key selector across all sources | 381 | 23 | 1 |

The voting rule used exact native values, treated missing and empty answers as abstentions, and resolved ties in the order assigned, relay, whole. A script submitted every assembled form. The extra completions of the browser's submit action in the last five rows therefore measure what the browser accepted after assembly. [Frozen protocol](design.md)

**Agreement concealed shared errors.** All three sources supplied the same nonempty value on 227 fields. They were right on 209 and wrong on 18. There was only one three-way vote with competing values. Two sources agreed on the wrong value, outvoting the correct one. Another 61 fields had two identical eligible answers, 131 had one eligible answer, and 17 had none. Across all 437 fields, **56 had no correct value in any archived source snapshot**, even counting blank values and native defaults. A better tie-break could not recover those answers. [Agreement and availability counts](summary.json)

The three collections used **2,846 model prompts**, **6.51 times** the 437 prompts used by assigned fields alone. Whole-session collection used 1,208 prompts over 23 sessions, relay used 1,201 over 307 sessions, and assigned collection used 437 value prompts across 230 jobs. Assigned recorded 138,924 input tokens. The original whole and relay traces supply prompt counts only. Model prompts vary in length and function. Human time, cash cost and visitor acceptance remain unmeasured. [Source workload](summary.json)

All three sources used the same frozen Qwen3-4B teacher with greedy decoding. They chose which controls to visit differently, but used the same narrative and field-specific value prompt when solving a given control. These results describe correlated answers on 23 reused training applicants. They give little reason to buy additional runs of this same value generator for this form. Whether independently recruited people or genuinely different extractors supply complementary correct values remains open. Downstream student performance on these fused demonstrations remains untested. [Value prompt](../model.py) · [Assigned collector](../assigned-fields/worker.py)

## Reproduce

Run from the repository root with the original whole/relay and assigned archives and pinned browser and grading dependencies. The runner checks the frozen protocol and both source designs. It captures all ordinary combinations in Chromium before grading, checks all original field grades, and replays the answer-key selector separately. Only aggregates and fingerprints are exported. [Browser setup](../../flight-handoff/README.md) · [Source collections](../assigned-fields/results/)

~~~sh
node --test experiments/form-handoff/redundant-values/fusion.test.cjs
FORMFACTORY_PYTHON=experiments/flight-handoff/.local/lm-venv/bin/python \
  node experiments/form-handoff/redundant-values/fusion.cjs > /tmp/rental-fusion.json
cmp /tmp/rental-fusion.json experiments/form-handoff/redundant-values/summary.json
~~~
