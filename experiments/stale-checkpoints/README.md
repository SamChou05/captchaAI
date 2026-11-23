# How much of a recorded browser workflow can run in parallel?

On 48 flight requests, independent contributors given the original action plan could perform compatible edits in **98 synchronized rounds for 173 two-action segments**. This reduces the number of rounds by 43%, an idealized 1.77-fold speedup. The largest compatible group on any one flight contained two or three segments. Waiting to assemble the form before clicking Submit mattered. Every standalone terminal fragment starting from the blank flight form received the minimum reward of −1. [Flight protocol](design.md) · [Numeric results](results.json)

The rental form behaved differently. Starting every segment from blank and merging its observed changes reproduced **all 23 final rental states**, including every mistake made by the original collector. Exactly **one of those 23 applications** was complete and correct. [Rental protocol](rental/design.md) · [Rental results](rental/results.json)

## Flight results

Every branch started in a fresh native browser context. The test covered every segment from every possible earlier segment boundary, including the correct boundary. All 406 branches restored successfully and all 715 attempted actions ran. The original plans covered 48 submitted trips, with 46 perfect official rewards and two partial rewards.

| Starting checkpoint | Segments with original entry / 173 | Segments with every directed effect preserved / 173 | Standalone submits with reward above zero / 48 | Merged final states reproduced / 48 | Merged perfect rewards / 48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact predecessor | 173 | 173 | 48 | 48 | 46 |
| One segment behind | 48 | 123 | 27 | 40 | 38 |
| Two segments behind | 48 | 123 | 2 | 40 | 38 |
| All start from blank | 48 | 123 | 0 | 40 | 38 |

The blank-start branches preserved the directed effects of 265 of 273 field actions. All eight differences came from adding a passenger. If two contributors each increase the passenger count from one to two on their own copy, their uploaded new values are both two. Applying both values to the shared form still leaves two passengers. Replaying the two increment intents in order on the shared form produces three. Serial intent replay reproduced all 48 original states and grades.

An exact-entry requirement admitted no concurrent segments on these traces. A more permissive test allowed different untouched fields while requiring each action to change the same fields from the same old to new values. A local Submit also had to match the complete original pre-submit state and grade. Under that rule, 46 trips needed two rounds and two trips needed three. These are optimal contiguous waves under the tested rule. The total of 98 rounds is a bound for a scheduler that already knows which groups will pass. It excludes interaction time, routing costs and contributor arrival times.

The frozen results use the key `positive` for a perfect official reward of one. Partial official rewards are possible. The [reward table](reward-summary.json) reports both reward above zero and perfect reward explicitly. All 48 assembled trips received reward above zero under each launch rule.

## Rental results

All 23 original plans remained in the comparison, including 14 that exhausted their action budget. When all fragments started from blank, only 23 of 307 had the same complete entry state as the original. Nevertheless, 252 of 307 reproduced every directed effect in the fragment, including its terminal check where applicable.

All 273 originally effective field edits had the same directed effect in the blank-start condition. Of 323 original field no-ops, 46 became visible writes because a contributor filled a value another had already entered. Eight affected text controls and 38 affected text areas. Every one of those writes was redundant by the time it reached the assembled form. All 26 rejected date proposals remained rejected.

All nine standalone terminal fragments triggered native submission, but none had the original terminal state or grading result. Clicking Submit on the assembled form restored all nine original submission outcomes. Both launch rules and serial intent replay produced 260 correct fields out of 437 and one fully correct application. No action timed out or went missing in either study.

## What this measures

The experiments measure browser compatibility **given an existing ordered action plan**. Each isolated contributor receives the original trip or applicant and the action selected by the original collector. A system dispatching a new task still has to discover those actions, know which work can proceed from the same checkpoint, resolve conflicting writes, and perform the final validation. The observed distinction is between an absolute assignment such as entering a city, and an update such as adding one passenger whose effect depends on prior state.

## Reproduce locally

Install the pinned Playwright / Chromium flight-study dependencies and benchmark checkout. For rental, restore the 23 original collection traces with digests specified in its lock. The scripts verify source and input hashes. Raw counterfactual rows are cached locally per case and design. From the repository root run

```sh
node --test experiments/stale-checkpoints/run.test.cjs experiments/stale-checkpoints/rental/run.test.cjs
node experiments/stale-checkpoints/run.cjs --run
python3 experiments/stale-checkpoints/verify.py
node experiments/stale-checkpoints/rental/run.cjs --run
```

The independent verifier enumerates every contiguous wave partition on all 48 flight plans and checks the dynamic-programming result. [Pinned flight setup](../flight-handoff/README.md) · [Rental archive setup](../form-handoff/README.md)
