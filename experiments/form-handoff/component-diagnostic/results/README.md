# What prevents exact rental-form completion?

**Supplying the correct value whenever a student chose a field brought exact completion to 49/72 expert-trained runs and 65/72 assigned-field-trained runs. Giving the students a complete field order, while letting them predict each value, yielded 0/72 in both groups.** These are repeated runs of 24 previously scored applicants across three fits. Both groups had scored zero exact completions when their students controlled the whole form.

| Training data | Field order | Field values | Exact applications / 24 | Explicit valid submits / 24 | Exact fields / 456 |
|---|---|---|---:|---:|---:|
| Expert demonstrations | Learned | Learned | 0, 0, 0 | 17, 17, 18 | 324, 330, 326 |
| Expert demonstrations | DOM order | Learned | 0, 0, 0 | 19, 19, 21 | 350, 342, 335 |
| Expert demonstrations | Learned | Reference | 13, 19, 17 | 24, 24, 24 | 445, 451, 449 |
| Assigned-field demonstrations | Learned | Learned | 0, 0, 0 | 0, 9, 3 | 157, 223, 184 |
| Assigned-field demonstrations | DOM order | Learned | 0, 0, 0 | 20, 22, 19 | 323, 326, 305 |
| Assigned-field demonstrations | Learned | Reference | 21, 23, 21 | 24, 24, 24 | 451, 455, 453 |
| Shared native ceiling | DOM order | Reference | 24 | 24 | 456 |

Values in each row are for training seeds 7, 17 and 27 in that order. The shared ceiling was run once. An exact application requires an explicit submit, browser acceptance and agreement with all 19 reference fields. The native browser can accept a submission with incorrect contents.

The public DOM schedule visited every control once and explicitly submitted. For the assigned-field students, this raised mean field accuracy from 41.2% to 69.7%, and valid submissions from 12/72 to 61/72. Yet at least one value remained wrong on every application. The largest remaining field errors included state (55/72 wrong) and preferred area (46/72 wrong). The original unrestricted assigned-field runs also had 575 incorrect fields that the student never tried to edit, alongside 229 incorrect fields it did attempt. Both coverage and prediction contributed.

Supplying correct values changed subsequent policy decisions. Each chooser saw the actual previous edits, corrected contents and updated list of blank fields. Every student explicitly submitted a browser-valid form on all 24 applicants in this condition. The remaining 23 expert-student field errors all came from skipping the populated pet selector, leaving its default “No” when “Yes” was required. The assigned-field students made nine residual field errors across seven runs, all on controls they skipped. These were four employer fields, two dates of birth, one state, one pet-ownership selector and one pet description.

Better value extraction is therefore necessary for a student restricted to a single DOM-order pass on these cases. Correct entries also helped the learned choosers reach the end of the task. A score obtained by editing mistakes in an old transcript cannot measure that feedback. The schedule and value effects overlap, particularly for the assigned-field students. For example, prescribing order gained 28.5 percentage points in exact-field accuracy on that group's learned values, and only 0.7 points once the values were correct. The reference-value intervention is privileged. These outcomes measure behavior on a reused diagnostic cohort and leave the performance of deployable value correction and real workers open.

## Verification

The worker verified the original prompt and token IDs before reusing 1,262 expert and 768 assigned-field value predictions. It generated the remaining 106 and 600 values, respectively, and recomputed every learned choice made after an oracle edit. A separate CPU audit regraded all 456 distinct snapshots and replayed all actions on 76 fresh native forms, including the first applicant of each writing layout for every condition and fit. All replayed final states, submit outcomes and audited grades matched. Run `node experiments/form-handoff/component-diagnostic/results/verify.cjs expert assigned` from the repository root. See the [expert outcomes](expert.json), [assigned-field outcomes](assigned.json) and [frozen protocol](../design.md).
