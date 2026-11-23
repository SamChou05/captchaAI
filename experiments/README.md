# Can two-action handoffs produce useful training data?

**Joined histories contain learnable information. The case for collecting them from visitors depends on whether that information survives a real handoff and what it costs to obtain.**

| Product question | Measurement |
|---|---|
| Do earlier contributors' actions contain useful information beyond the current screen? | On 183 held-out human web tasks, joined histories raised next-element accuracy from 11.18% to 13.84%. A fresh official test confirmed a 2.59-point gain on new tasks from familiar sites. The primary test on 10 unfamiliar sites found a 0.41-point gain with a 95% interval of −3.50 to +4.37 points. [Initial study](human-action-history/) · [Official replication](human-action-history/official-context/) |
| If fragments are easier to acquire, would twice the volume match the quality of whole data? | With full history at deployment, a model trained on 630 retrospectively fragmented human tasks scored 10.81%, versus 11.81% from 315 full-history tasks. The paired difference on the 10 unfamiliar sites was −0.99 points (95% interval −4.47 to +1.97). The break-even volume and actual cost ratio remain open. [Data-volume comparison](human-action-history/volume/) |
| Can a small student use independently generated pieces to finish an entire task? | On 72 new flight requests, students trained on model-contributed fragments averaged 18.1% exact completion, versus 0% before training and 25.0% from whole-session data. All students struggled on the longer rental form. [Flight comparison](flight-handoff/results/qwen-flight/) · [Rental comparison](form-handoff/results/qwen-rental/) |
| Does joining the same actions improve the autonomous student? | In a direct flight test, joined training scored 17.6% and fragment-only training 2.3% with full history at deployment. Fragment-only training scored 16.7% when deployed with short history. All students acted alone from the start. The gain depended on what the deployed policy received. [Paired history experiment](flight-handoff/results/qwen-flight-history/) |
| Can visitors do this in five seconds? | On 255 recorded human workflows, 187 could fit if split every two actions with instantaneous handoffs. Adding two seconds of orientation per handoff lowered that to 156. On separate recordings that originally took more than five seconds, allowing earlier stops fit 22/91 workflows versus 8/91 at fixed two-action stops with the same two-second assumption. [Timing](human-session-budgets/) · [Adaptive stops](human-session-budgets/adaptive/) |
| Can multiple visitors start at the same time? | When the original action plan was supplied, independently replaying form edits from blank reproduced all 23 serial rental outcomes, including failures. On flights, combining recorded field values lost eight perfect trips because separate passenger increments overwrote each other. [Native replay and conflict analysis](stale-checkpoints/) |

Repeating the same kind of task also mattered. In a separate sample of submitted Mechanical Turk assignments, the second trial's first deliberate input came 1.07 seconds sooner on average after giving each of seven task types equal weight. A first-time visitor entering another person's workflow may behave differently. [First and repeated trials](human-session-budgets/repeated-trials/)

On 24 fresh rental applicants, pruning repeated no-change training actions raised field accuracy from 10.0% to 37.9% for relay students and from 18.1% to 34.6% for whole-session students. Every policy still scored zero on fully correct applications. [Pruning results](form-handoff/results/qwen-pruned/)

A separate study of genuine crowd-contributed dialogues found that a learner trained to update its own compact 15-slot booking state recovered every tracked field on 26.7% of 847 active development conversations, versus 14.9% from linked text and 5.3% for a compact learner trained to predict all slot values directly. The strongest updater reached 25/204 on long multidomain conversations. This measures booking-state recovery from observed human dialogue. [Crowd collection and first comparison](crowd-dialogue-handoffs/) · [Compact checkpoint test](crowd-dialogue-handoffs/recovery/)

## Original whole-session and relay training comparisons

| Held-out measure | Base student | Whole-run training | Joined relay training |
|---|---:|---:|---:|
| Flight searches completed exactly, 72 trips | 0% | 25.0% | 18.1% |
| Rental applications completed exactly, 23 applicants | 0% | 0% | 0% |
| Rental fields exactly correct, same 23 applicants | 9.4% | 16.9% | 14.1% |

Trained scores are averages over three matched adapter initializations on the same evaluation cases. On flights the relay minus whole differences were −8.3, −23.6 and +11.1 points. On rental fields the average difference was −2.8 points with a 95% paired applicant-bootstrap interval of −7.8 to +2.1. Field accuracy was a secondary measure. Neither workflow established the prespecified illustrative ten-point tolerance on full-task completion. [Flight results and dataset](flight-handoff/results/qwen-flight/) · [Rental results and per-applicant scores](form-handoff/results/qwen-rental/)

## What the collection process delivered

The same frozen Qwen3-4B model acted as the contributor in both arms. One session saw the history of its entire workflow. The relay opened a new context every two operations and inherited the goal and current form. Separate Qwen2.5-0.5B students trained on equal numbers of action targets per case. Each student then attempted the entire workflow alone from the beginning.

On flights the relay yielded 46 exact replayable trips from 48 attempts; whole collection yielded 45. On the longer form both arms yielded one exact application from 23 attempts. The relay successfully transferred browser state across 284 handoffs. Restoring those rental forms by replaying accepted edits cost 3,738 additional browser operations. The simulations used local model inference with no cloud or API charges. Visitor acquisition, abandonment, onboarding time and publisher payments were unmeasured.

## Decision

Keep the collection infrastructure. **Defer broad publisher rollout until a student trained on whole demonstrations can reliably complete the longer task.** For the next test, retain failed attempts in the cost calculation, compare training with and without repeated no-change edits, and preserve useful correction actions. Use fresh applicants for the next evaluation because these cases informed that intervention. For example, 69% of trained students' rental field proposals selected the pet-description field without changing its value.

If that whole-run control works, a small paid human comparison can answer the commercial question: at the same total spend, including failed visits and reorientation, how many verified demonstrations does each method yield, and how well do their students complete unseen tasks? A favorable answer to both questions would justify expanding traffic.

Both studies use text-accessible controls on original browser forms. The flight adapter carries out city and date entry after the model selects the field. The rental agent must predict the actual field value. These results apply to short-context contributors with identical model weights and observable form state. Workflows involving hidden decisions, multiple applications or different human skill levels need their own evidence. [Reproduce flights](flight-handoff/) · [Reproduce rental applications](form-handoff/)
