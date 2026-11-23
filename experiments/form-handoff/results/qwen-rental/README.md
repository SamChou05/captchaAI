# Whole versus relay training on rental applications

**No student completed a single held-out application correctly.** Each of six trained policies and the base model attempted the same 23 unseen applicants. Whole-session training improved average exact field accuracy from 9.4% to 16.9%. Relay training reached 14.1%. The relay minus whole difference was −2.8 percentage points, with a paired applicant-bootstrap interval from −7.8 to +2.1 points, conditional on the three fitted seeds. This is a secondary field-level result. The primary comparison of complete applications hit a floor.

| Student | Exact applications out of 23 | Exact fields | Native submissions out of 23 |
|---|---:|---:|---:|
| Base | 0 | 9.4% | 0 |
| Whole, seed 7 | 0 | 4.8% | 0 |
| Relay, seed 7 | 0 | 26.3% | 0 |
| Whole, seed 17 | 0 | 30.9% | 2 |
| Relay, seed 17 | 0 | 6.4% | 0 |
| Whole, seed 27 | 0 | 15.1% | 0 |
| Relay, seed 27 | 0 | 9.6% | 0 |

The ranking changed with training seed. Averaged over the three fits, the field-level gain over the base was +7.6 points for whole data and +4.7 for relay data. The paired applicant-bootstrap intervals were +4.0 to +11.3 and +0.7 to +9.2 points, respectively. Each exact-completion comparison had a conservative simultaneous lower bound of −18.8 points for relay minus whole. The study did not satisfy the illustrative ten-point tolerance for whole-task performance. [Numeric results](summary.json) · [Per-applicant scores](scores.jsonl.gz)

## Collection and cost

The same Qwen3-4B collector attempted the same 23 applicants in each arm. Eight whole sessions and nine relay runs explicitly submitted. **Each collection method produced one fully correct application.** Whole collection got 53.3% of fields exactly right and used 608 model decisions. Relay collection got 59.5% right and used 605 decisions. The final browser state of every collected case replayed successfully. All partial and stalled cases stayed in the comparison.

The relay used 307 separate sessions and 284 handoffs. A handoff happened after two proposed field edits regardless of success. The median number of distinct fields actually changed was eight for whole sessions and ten for relay sessions. Eight whole cases and 11 relay cases changed at least 16 different fields. Every incoming session opened a fresh browser context. Reconstructing its form by replaying prior accepted edits took **3,738 extra native edit operations**, separate from the model decisions and the final replay audit. The frozen collector used about 17.1 minutes of inference for whole collection and 15.0 for relay collection on the local machine. These figures measure machine collection only.

## Why exact performance failed

Of 4,116 field proposals across the six trained policies, only **427 changed the form**. On 2,840 proposals the student selected the pet-description control and left its value unchanged. The collector also repeated edits, and the training recipe retained those actions. The whole dataset contained 126 pet-description targets among 583 matched examples, compared with 92 in the relay dataset. A follow-up can directly test whether removing repeated no-change training targets helps either student finish; the original logs should still count them toward collection effort.

Exact transcription can penalize legitimate paraphrases. In seven of 23 held-out narratives, the published additional-comments target string was absent under the diagnostic’s literal normalization. All 23 contained the reference full name, email and street address. Even with this metric limitation, failure to submit is separate and observable: only two of 138 trained-student attempts reached a native submission. [Literal-coverage diagnostic](narrative-coverage.json)

## Reproduce

Each adapter trained on 583 matched field-operation examples for 438 updates with 90,112 trainable parameters. The six fits took 40.6 minutes in total on an M2 Max. The arms had equal edit-target exposure, with different text lengths. The [runner](../../README.md) describes the original FormFactory template, native submit rule, case split, model access to visible controls, raw and normalized graders, and inference methods. [Frozen design](../../design.json)

The compact per-applicant export contains numeric grades, aggregate action counts and per-field scores. Running the frozen command regenerates the detailed training examples, actions and adapters locally.
