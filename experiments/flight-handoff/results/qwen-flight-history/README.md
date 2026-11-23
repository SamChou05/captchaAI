# What does joining the same flight actions add?

**A student trained on joined actions completed 17.6% of trips with full action history, compared with 2.3% for a student trained on the same actions in fragments. With a fragment-sized history at deployment, the fragment-trained student reached 16.7%.** The browser state remained available in every condition. Every student, including those with short histories, attempted the whole trip alone.

![Exact flight completion for the two training formats under both deployment interfaces](history-comparison.png)

Seventy-two new trip requests were disjoint from 212 prior requests. Each pair of students received the same 318 supervised actions and pre-action browser states from 48 matched relay demonstrations. For 223 training examples, the joined version supplied actions from an earlier contributor. Removing them left the current fragment's zero or one prior actions. The three new fits used the same seeds, example ordering, initial model and 240 optimizer updates as the archived joined fits. [Frozen design](../../history-design.md) · [Source, data, model and goal hashes](../../history-ablation.lock.json)

| Training data | Action history at deployment | Seed 7 | Seed 17 | Seed 27 | Mean exact completion |
|---|---|---:|---:|---:|---:|
| Base model | Full | 0/72 | Same base | Same base | 0.0% |
| Whole-session demonstrations | Full | 9/72 | 22/72 | 14/72 | 20.8% |
| Joined relay actions | Full | 13/72 | 12/72 | 13/72 | 17.6% |
| Fragment-only relay actions | Full | 0/72 | 3/72 | 2/72 | 2.3% |
| Joined relay actions | Reset every two actions | 0/72 | 0/72 | 0/72 | 0.0% |
| Fragment-only relay actions | Reset every two actions | 14/72 | 10/72 | 12/72 | 16.7% |

The primary joined-minus-fragment contrast with full history was **+15.3 percentage points**, with a 95% paired trip interval of +9.7 to +21.3. All three matched fits favored joining under that interface. Switching both students to fragment-sized history reversed the direction to −16.7 points (−24.5 to −9.7). Comparing each training recipe under its matching interface, fragment-only minus joined was −0.9 points (−10.2 to +8.8). That interval leaves room for a material difference in either direction. Each interval conditions on the fitted adapters and resamples complete trips after averaging the fits. No native episode timed out in the 1,152 evaluations. [All paired contrasts](summary.json) · [Individual outcomes](scores.jsonl.gz)

This separates two possible products. For a customer whose policy consumes an ordered action history, reconstructing the prefix materially improved performance on this task. A customer that trains and deploys on the current checkpoint plus a short action history can learn from the same fragments without reconstructing that prefix for the student. Both recipes still used real inherited browser state, a trip goal, action labels and an aligned trace for evaluation. The relative value of joining may differ on tasks whose current screen hides important previous choices.

The flight interface supplies the requested values when a model selects city or date controls. The result covers this browser, the frozen models and these requests. It does not estimate human collection costs. From the flight study directory, run `node history-ablation.cjs --lock` to verify the frozen inputs and `node history-ablation.cjs` to fit, evaluate and reproduce the compact export. The historical control adapters are expected under `.local/model-study/main-da6b7d422e97`. [Original flight study and setup](../../)
