# Explicit slot updates made the compact checkpoint competitive

On the previously unscored MultiWOZ development split, a compact model reading only the current exchange and its own preceding 15-slot checkpoint recovered the exact final tracked state in **226 of 847 active dialogues (26.7%)**. It learned when to copy, clear or set each slot, with extra loss weight on changes. The preceding study's direct compact classifier reached **45 of 847 (5.3%)** on this same cohort. The improvement was **21.4 percentage points**, with a paired dialogue-bootstrap 95% interval of **18.5 to 24.3 points**. The compact update model used gold preceding states during training and only self-predicted states during evaluation. [Frozen protocol](design.md) · [Aggregate results](results.json)

| Model | Final exact tracked state, 847 active dialogues | Final exact tracked state, 204 long multidomain dialogues | Correct on 3,950 changed slot values |
| --- | ---: | ---: | ---: |
| Direct compact state classifier | 45 (5.3%) | 0 | 26.2% |
| Linked transcript classifier | 126 (14.9%) | 1 | 42.6% |
| Compact updater trained on gold preceding states | 226 (26.7%) | 25 | 67.5% |
| Compact updater trained on out-of-fold model states | 170 (20.1%) | 4 | 60.8% |

The out-of-fold recipe generated imperfect training checkpoints by running three provisional models on dialogues withheld from their own fitting. It beat the linked-text classifier by **5.2 points** (95% interval **2.4 to 8.2**) but trailed the gold-predecessor updater by **6.6 points** (95% interval **3.7 to 9.7**). It required 1,362,624 training dialogue-turn passes across its provisional and final fits, compared with 454,208 for a single fit. Both updaters trained on targets derived from the same 56,776 original user turns.

The error-exposed updater repaired 314 of 6,585 previously wrong, still-relevant nonempty slot values (4.8%). The gold-predecessor updater repaired 85 of 4,533 (1.9%). But the error-exposed updater also overwrote 432 of 10,127 previously correct, stable values. The gold-predecessor updater overwrote eight of 12,179. The denominators differ because each tracker proceeds along its own prediction history.

Always carrying the initially empty form succeeded on all 153 all-empty dialogues and zero active ones. Carrying the gold-trained updater's own *penultimate* prediction succeeded on 225 active final turns, close to its final 226. Its accuracy on new or changed slot values across the full dialogue separates actual update skill from that last-turn persistence.

The original compact and linked models reproduced their previous fitted parameter hashes exactly before deployment on the fresh dev cohort. The trial changed both the training target and the loss weighting relative to the earlier direct classifier. It establishes that this particular compact updating recipe can carry valuable information across a dialogue. It leaves reliability on long multidomain tasks open; even its best model missed 179 of 204. The inputs are recorded human conversations, and outcomes cover 15 categorical slots.

## Reproduce

Use the [original study's pinned Python requirements](../requirements.txt) and training-data download. From this directory run

```sh
python fetch_dev.py
python -m unittest test_recovery
python run.py run
python verify.py
```

The verifier checks that every training turn received exactly one out-of-fold checkpoint, that prediction histories reset between dialogues, that comparison weights match, and that reported primary, update-repair and paired counts agree with the saved predictions. [Recovery source manifest](source.json) · [Dataset attribution and original collection protocol](../design.md)
