# Can 32 corrections teach an assistant to repair a wrong plan?

**Result.** The learned simulator predicted what people mentioned more accurately than a hand-written mixture. Their downstream assistants each recovered the intended database result on about 15.8% of failed proposals. A different way of extracting the correction from the same comments raised recovery to 17.7%. The empirical case favors measuring what the user wants changed before investing in a learned simulator. These are offline results on corrections to query plans. The timing and usability of the calendar pilot remain open.

## Source and scope

In SPLASH, crowdworkers saw a question and a plain-language explanation of a proposed query. They judged whether the proposal satisfied the request and, when it failed, could write a correction. The release gives each correction, the erroneous proposal, 20 parser candidates, and a reference query. It supplies a correction-stage analogue for the game. The public files contain corrective comments without corresponding acceptances, timeouts, first-response times or participant identifiers. The database split establishes transfer to held-out task schemas. User independence is unverified. In the later NL-EDIT paper, the full model achieved 41.17% correction accuracy on the authors’ metric and the feedback ablation reached 19.81%. That task uses complete written feedback. [SPLASH collection](https://aclanthology.org/2020.acl-main.187/) · [Public release](https://github.com/MSR-LIT/Splash) · [NL-EDIT, Table 3](https://aclanthology.org/2021.naacl-main.444.pdf)

## Offline experiment

1. Group rows by database, question, proposal and reference. Keep the multiple feedback responses within each context, and weight each context equally. Training uses 620 contexts across 103 databases where the proposal is the parser’s first choice and its 20 candidates include the reference after case, spacing and literal normalization. The official test split provides 962 comments in 506 contexts across 20 disjoint databases. All test contexts are kept regardless of whether a repair is available.
2. Compress a comment into the first explicitly named schema identifier or operation that distinguishes candidates, using literal matches with a fixed alias list. Use an “other” token when no term matches (8.6% of test responses, context-weighted). This is a lossy proxy constructed from completed written feedback. The original workers had no single-tap interface. The cue menu uses only the candidate plans.
3. Fit a conditional softmax simulator using one real cue per sampled training context, with 8, 32 or 128 contexts and 20 random seeds. Its inputs include the known desired plan and whether each term was added, removed, retained, or absent. Its output is a probability over the possible user cues. Score the probability of the actual cues on all held-out contexts using negative log likelihood in nats.
4. Train a separate one-step assistant by fitting ridge regression to the reward for choosing each of the 20 candidates. The reward is exact normalized plan match at training. Optimize the expectation over the simulator’s possible cues for all 620 training contexts. At test the policy receives the parser candidates, question features and a cue derived from a **real held-out comment**. Gold is held out of policy inputs. This is a fixed-action, supervised policy experiment. Multi-turn adaptation and language-model training remain outside the measured outcome.
5. Execute the selected query and reference on the corresponding Spider database, opened read-only. Match whole rows including duplicates, honoring order when the reference has ORDER BY. Restore anonymized constants from the visible proposal in order when counts match and use 1 for a new LIMIT. Unresolved bindings, execution errors and resource caps count as failures. Of 506 contexts, 499 references run, 470 have nonempty results, and 419 have a nonempty reference and an unsuccessful initial proposal. The primary metric is recovery on these 419. Of these, 390 initial proposals run but return the wrong result. A correct result on one database instance may coincide accidentally. The [results](results.json) also include exact normalized queries, executable wrong proposals and literal-free cases.

## Results

| Training feedback | Simulator loss ↓ | Execution recovery ↑ |
|---|---:|---:|
| No cue | — | 14.80% |
| Hand-written changed-term simulator | 2.858 | 16.51% |
| Hand-written salient-term mixture | 2.062 | 15.83% |
| Fitted on 8 human corrections | 2.107 | 15.6% |
| Fitted on 32 human corrections | 1.922 | 15.81% |
| Fitted on 128 human corrections | 1.812 | 16.1% |
| Direct policy fit on 32 real cues | — | 15.52% |
| Direct fit on all available training cues | — | 16.19% |
| Best available candidate, privileged | — | 43.20% |

The salient mixture assigns 50% mass to changed terms, 30% to terms in the desired plan, 10% to “other,” and 10% uniformly. The learned 32-example simulator improves loss by **0.141 nats** (95% interval 0.076–0.196). Its downstream difference is **−0.03 percentage points** (−0.67 to +0.67). Compared with the changed-term simulator, its recovery difference is −0.70 points (−1.79 to +0.82). All-real training beats no-cue training by 1.39 points (+0.15 to +3.01). Randomizing the observed cue in the all-real policy reduces recovery to 13.28%. The ranker has substantial headroom relative to the candidate ceiling. This is a small model with a single extracted term. Better simulators could matter for other policies.

**Exploratory follow-up after inspecting the first results.** Choose the first named term missing from the proposal, falling back to the original cue. This uses the feedback and visible proposal only. The 32-example pipeline rises to **17.70%**, a gain of 1.90 points (+0.37 to +3.93). A simple hand-written simulator favoring added terms reaches **18.62%** on the same revised cue. If an oracle supplies a genuinely changed term at both training and test, recovery reaches 21.47%. This last number uses the reference at test and is a diagnostic of cue specificity. In the pilot, tapping the field the user wanted changed is worth comparing with a generic interruption. That interface hypothesis requires participants.

Intervals use 5,000 paired bootstrap draws of the 20 databases with fitted models fixed, after averaging outcomes across training seeds. They capture task-cluster variation. Multiple comparisons and secondary analyses are exploratory. No feedback from the new pilot was collected. [Full metrics](results.json) · [Database-level counts](per_db.csv)

## Reproduction and data terms

Run `python3 study.py` here with NumPy and SciPy. The numeric packets contain candidate feature vectors, source row indices, anonymous cue indices and derived scoring bits. They exclude the source questions, feedback text, SQL text, participant metadata and database contents. The only source strings in the packets are database IDs. To rebuild the packets, run `python3 prepare.py` with curl and network access. It retrieves the pinned SPLASH archive, downloads only the selected SQLite members by byte range from a [pinned Spider mirror](https://huggingface.co/datasets/HAL-9001/spider-databases/tree/4a01bbac6520cd35b216db9e1724e5e1ada60aa4), checks the [member hashes](db_sources.json), and removes the temporary inputs. The programs write within their own directory. Verified with Python 3.12, NumPy 2.3.5, SciPy 1.18.1 and SQLite 3.53.1. For byte-for-byte local comparison set `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1` when running study.py.

The numeric packets are adaptations of SPLASH by Ahmed Elgohary, Saghar Hosseini and Ahmed Hassan Awadallah, with task material from Spider by Tao Yu and colleagues. The SPLASH release and these derived data are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Pinned original with attribution](https://github.com/MSR-LIT/Splash/tree/ce6f552b426f973a313d71604fdc06eb23f98069) · [Spider project](https://yale-lily.github.io/spider)
