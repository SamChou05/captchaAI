# Does pruning repeated training targets help a student finish the rental form?

This analysis plan was written after diagnosing the original B12 rental study and before scoring the follow-up cohort. The original held-out applicants informed the intervention. None are part of the new evaluation.

## What changes

Reuse all 23 original training applicants in both collection conditions. Start from the 583 action targets already selected per condition. For a given applicant and field/value pair, keep at most one selected no-change attempt in a stretch of the original trajectory where the visible form values stayed identical. Start a new stretch on every real change, including a correction or a return to a previous state. Preserve submissions and effective changes. The full observed prefix stays in each example. All collection attempts and handoffs still count toward effort.

Within each applicant and collection condition, repeat surviving examples deterministically until the original number of training targets is restored. This compares two ways of weighting the same collected actions at fixed update count. Students keep the original model, optimizer, three epochs, batch size four, and matched seeds 7, 17 and 27. The six archived adapters provide raw controls. Six new adapters use the pruned targets. The base student is an additional reference.

## How we will judge it

Evaluate each policy once per fresh applicant, acting alone on the original B12 browser form with the original observation, action interface and 30-field-proposal cap. Use 24 locally authored synthetic applicants with several prose layouts, plus two separate fixtures for setup checks. Freeze their documents and references before scoring. No adapter selection, prompt tuning or stopping based on the evaluation results. These applicants extend the evaluation and are separate from the official FormFactory applicant set.

The primary outcome is an explicit native submission with all 19 scored fields correct. Report raw and cleaned policies side by side, the change within each collection condition, and the cleaned relay-minus-whole difference. A whole-trained model must show an advantage over base on the primary outcome for a zero or small gap to be evidence that the relay could substitute for useful whole runs. Also retain the original illustrative ten-percentage-point tolerance for relay losses. Report conservative bounds and the three seed-specific results; equal scores at the floor cannot establish parity.

Secondary outcomes include fraction of fields exactly correct per applicant, explicit submissions, actual changes to browser state, and attempts to fill the pet-description control that leave it unchanged. For field accuracy, bootstrap paired applicants within prose layout after averaging matched fits for each applicant. This reflects uncertainty about applicants within these layouts, conditional on the fitted seeds. It does not estimate uncertainty over possible fits. Keep all evaluation attempts in denominators. Inspect field improvements and reduced stalling separately from complete submissions.

If pruning improves completion, it justifies testing the collection method on a task with a working whole-run control. If fewer actions stall but completion stays at the floor, pruning alone is insufficient for this setup. If the whole-run control still fails, these results cannot answer how close a relay is to a reliable long-horizon demonstrator. No outcome here measures human visit costs, abandonment, data sales or publisher demand.
