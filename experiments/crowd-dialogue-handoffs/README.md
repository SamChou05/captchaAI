# Dialogue history helped recover earlier facts on MultiWOZ

A linear student reading linked human exchanges recovered the exact final 15-slot state in **137 of 849** held-out dialogues with at least one tracked value. The same classifier family using only the last exchange succeeded on **3 of 849**. The linked advantage was **15.8 percentage points**, with a paired dialogue-bootstrap 95% interval of **13.3 to 18.3 points**. An exchange includes the user message and the immediately preceding wizard message. [Frozen study protocol](design.md) · [Aggregate results](results.json)

MultiWOZ provides a documented precedent for a multiworker workflow. Both contributors could read previous dialogue, and the wizard's form constraints and database queries persisted between turns. The authors report that multiple crowdworkers contributed to individual dialogues. These data do not identify which turns involved a change of worker. Version 2.2 revises the annotations used for state tracking. [Original collection, §3.3](https://aclanthology.org/D18-1547.pdf#page=4) · [MultiWOZ 2.2](https://aclanthology.org/2020.nlp4convai-1.13/)

| Information available to the student | Exact final state, 849 active dialogues | Exact final state, 180 long multidomain dialogues |
| --- | ---: | ---: |
| One exchange | 3 (0.4%) | 0 |
| Two exchanges | 47 (5.5%) | 0 |
| Linked dialogue text | 137 (16.1%) | 2 |
| One exchange and the student's preceding 15-slot prediction | 62 (7.3%) | 0 |
| Linked dialogue text and the student's preceding prediction | 67 (7.9%) | 0 |

All five students trained on the same 56,776 user-turn targets in 8,437 official training dialogues. Evaluation covered all 1,000 official test dialogues. The primary denominator excludes 151 dialogues with no final value in the 15 tracked hotel, restaurant and attraction slots. On all 1,000 dialogues, always predicting empty succeeds 151 times and the linked model succeeds 283 times. The long multidomain stratum requires at least eight user decisions and nonempty final slots in at least two tracked domains. Two successes there leave reliable long-horizon performance unestablished.

The input available at deployment mattered. When the linked-trained model received only the last exchange at evaluation, it recovered zero exact active final states. These results support keeping joined history available to the deployed tracker. They do not demonstrate that training on history alone improves a tracker subsequently restricted to one isolated input.

The difference came from retention. Across 16,538 slot observations whose nonempty value persisted, linked text recovered **53.9%** and one exchange recovered **9.0%**. On 3,955 newly added, replaced or cleared values, one exchange did better, **46.9%** versus **42.8%** with linked text. The compact checkpoint recovered **30.1%** of persistent values and **26.3%** of updates. Its training used true preceding state, while deployment used its own predictions. Adding text to that checkpoint improved final joint accuracy by only 0.6 points (paired 95% interval −0.4 to +1.6). This implementation does not establish the best accuracy achievable with a compact checkpoint. [Retention and update counts](retention.json)

No current or future wizard replies, database results, gold frame, domain list or previous annotated states entered the held-out model inputs. Every response was supplied by the human transcript. These outcomes measure exact recorded state over the selected categorical slots. They leave autonomous dialogue completion, commercial value and the behavior of people answering short website prompts untested.

## Reproduce

Install the Python packages in [requirements.txt](requirements.txt). From this directory run

```sh
python fetch.py
python -m unittest test_study
python study.py run
python verify.py
```

The fetcher verifies the official Git blob of every required file. CPU training uses one compute thread. Fixed input hashes, dependencies and experiment settings are in the [run manifest](lock.json) and [source manifest](source.json). Dialogues and prediction caches remain local. Dataset attribution and source licenses are documented in the [protocol](design.md).
