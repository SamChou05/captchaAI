# Can two-action handoffs produce useful training data?

**The relay produced data a smaller model could learn from. These experiments did not establish that it can reliably replace whole-run demonstrations or reduce human collection costs.** The flight comparison found a seven-point average gap in exact completion. The longer application exposed a more basic failure: students trained either way repeatedly edited the same field and almost never submitted.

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
