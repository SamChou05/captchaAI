# Whole versus relay training on flight search

The relay produced 46 exact, replayable demonstrations in 48 attempts. Whole sessions produced 45. On 72 unseen trips, all six fine-tuned students improved on the base model’s zero exact completions. The whole-trained models averaged 25.0% exact completion across three training seeds, compared with 18.1% for the relay-trained models. **The observed gap averaged 6.9 percentage points. The data do not establish that relay training stays within the prespecified ten-point margin.**

| Training seed | Whole, exact out of 72 | Relay, exact out of 72 | Relay minus whole | One-sided 95% simultaneous lower bound |
|---|---:|---:|---:|---:|
| 7 | 16 | 10 | −8.3 points | −24.1 points |
| 17 | 29 | 12 | −23.6 points | −40.5 points |
| 27 | 9 | 17 | +11.1 points | −10.5 points |

The policies saw the same 72 requests at every seed. Treating the three scores as 216 independent tests would overstate precision. The positive control was strongest at seed 17, where whole training raised exact completion from 0 to 29/72. The individual-seed intervals and the separately calculated comparisons to the base model are in the [summary](summary.json).

## Collection

One Qwen3-4B session worked through each whole trip. In the relay a new context took over the live browser after every two actions. Both arms submitted every trip, with 361 whole-session decisions and 321 relay decisions. The relay used 173 short sessions and 125 handoffs. Actual action sequences differed across the two arms on 32 of 48 matched trips. Replaying all 682 actions in new browsers reproduced every recorded state and submitted grade. The whole arm used 8.0 model decisions per exact replay and the relay used 7.0. These are local model costs. Website abandonment, human reorientation and publisher compensation were outside this experiment.

## What failed

All six trained students submitted all 72 test trips. At submission they had filled the visible cities, trip direction and travel dates correctly. The passenger count was wrong on **41–55 trips per trained policy**. Cabin errors ranged from 2–36 trips. These counts can overlap. The visible state stores a city name, so an apparently correct Portland can still score poorly if the browser chose the wrong airport.

Equalizing the number of action labels did not equalize their content. The 318 selected whole-run actions included 17 passenger-decrement examples. The 318 relay actions included zero. This gives us a concrete follow-up: measure whether preserving recovery examples improves exact completion. The imbalance alone does not establish why the arms differed. [Exact training inputs](training-labels.jsonl.gz) · [Per-trip scores, actions and final decision screens](evaluation.jsonl)

## Reproduce or inspect

The [runner and protocol](../../README.md#run-the-pretrained-model-comparison) describe the two pinned checkpoints, field-level browser operations, splits, training settings and interval construction. Each fitted adapter had 90,112 trainable parameters and received 240 optimizer updates. The same-benchmark historical human demonstrations were used only for the earlier reference audit. This experiment used independently generated model demonstrations for training. [Collector model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Student model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

The [demonstrations](demonstrations.jsonl.gz) contain each original goal, segment, observation, action, resulting state and replay audit. The compressed datasets are newline-delimited JSON. Each row in the [evaluation log](evaluation.jsonl) identifies one policy and one test trip. The six original fitted adapters can be restored and verified from the [control recovery bundle](recovery/README.md). The base models and local Python environment use the pinned dependencies.
