# Can expert demonstrations teach the student to finish B12?

Freeze this protocol before collecting expert trajectories or fitting the student. Earlier studies found a floor on complete rentals when the collector itself frequently stalled. This pilot measures what the same student can learn from a deterministic, answer-key-assisted teacher using the same real form. The researcher and operator had not inspected student scores on the shared follow-up cohort when selecting this control.

## Demonstrations and their interpretation

Use the 23 original training IDs and no other applicants for training. The teacher reads the published reference row, walks the form in native DOM order, and proposes one edit per representable value that differs from the current control. It skips an already-correct default, respects the visible menu options, normalizes dates for HTML date inputs, and explicitly submits. A rejected action is recorded and the teacher continues. The browser captures every state, action and native submission. Independently replay the captured actions and verify that the final native submission snapshot agrees for each applicant.

Grade each submission against its own original reference. Report full successes, field scores, unreachable or rejected edits, actual edits, and the number of reference values present literally in each original training narrative. Literal coverage measures copying opportunities. An absent literal may still be inferable. Answer-key assistance can resolve values a contributor seeing only the narrative could not recover.

## Post-training

Keep the original pinned Qwen2.5-0.5B-Instruct model, prompt, action space, 30-field-proposal evaluation cap, four-example batches, three epochs and initialization seeds 7, 17 and 27. Fit one independent LoRA per seed. A label includes the actual pre-action visible state, the applicant narrative, the complete observed action prefix and the expert's next action. Preserve every action and every applicant, including unsuccessful submissions.

Start with the original matched allowance per applicant. Raise any allowance below that applicant's observed expert sequence length to keep every unique action once. To restore the total of 583 slots, take the excess one slot at a time from the applicant with the largest allowance remaining above their unique-action count, breaking ties by numeric applicant ID. Fill extra slots for each applicant evenly across original actions in a hash-ranked order independent of outcomes. Publish all allowances and repeat counts. Each fit has 1,749 supervised action exposures and 438 updates. Prefixes, individual applicant weights, actions and the total number of text tokens may differ from the earlier collectors.

## Evaluation

Each expert-trained student and a freshly run base student acts alone starting from the blank original native form on the same 24 synthetic applicants (IDs 1001–1024) specified for the earlier pruning follow-up. Each of the four existing prose layouts occurs six times. These applicants are disjoint from training. They are reused across experiments to support paired comparisons. No held-out answers, expert decisions, teacher status or grading feedback enter the student's action prompts. There is no model or seed selection, floor-based stopping, or tuning against held-out results.

The primary outcome is an explicit native submission with all 19 reference fields correct. Report counts per seed, base, native submissions, exact field fraction, number of actual edits, failed and timed-out episodes, plus each applicant's metrics. If only the teacher completes the form, the form and grader permit completion but these demonstrations did not establish a working student control at this budget. If a student completes held-out cases, report the rate and its consistency across seeds. This pilot changes teacher privilege, action order and demonstration quality together. It cannot isolate the contribution of handoff reconstruction or establish the economics of human collection.
