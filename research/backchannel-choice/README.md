# Does a listener’s “mhm” help predict acknowledgments on other turns?

**Most of the transferable benefit came from learning how often people respond.** On 269 held-out windows, the frozen MaAI specialist predicted 30.6% on average, against 12.4% observed. Calibrating its score with 60 listener observations from other turns reduced error from **25.34 to 15.27 percentage points**. An exploratory adjustment using just the total number of acknowledgments among those 60 reached **15.34**, preserving MaAI’s ranking exactly. The difference was −0.07 points, with a conditional turn-resampling interval of [−0.64, +0.49]. The case for collecting precise, clip-specific timing labels to improve a trained model remains open.

| Training votes per fit | Calibrated specialist | Add score history and quiet time |
|---|---:|---:|
| 60 windows × 1 listener | 15.27 | 15.77 |
| 20 windows × 3 listeners | 15.46 | 16.23 |
| 12 windows × 5 listeners | 15.73 | 16.97 |
| All 2,025 or 2,144 source votes | 14.21 | 14.13 |

Error is RMSE against the fraction of 15 held-out listeners who vocalized in the next 500 ms. A constant learned from 60 × 1 scores 16.17. Breadth wins modestly on average. The calibrated specialist trained on 60 × 1 beats 12 × 5 in 60% of paired draws, with a central 95% spread of −4.17 to +2.15 points. Adding features at 60 × 1 raises error by 0.51 points. Independent Silero detection on the test tracks gives 15.11 for the calibrated specialist and 15.57 with extra features.

**If the response rate is already known**, shifting MaAI’s log odds to match the earlier training-list pilot rate (55/420 or 55/432) gives **14.55 points with zero additional labels**. Updating that rate with 60 new votes also gives 14.55. This exploratory check uses a larger historical label budget. It tests the marginal benefit of refreshing the rate within this corpus.

## What was held out

- The Tufts study elicited acknowledgments during 55 English turns from 17 conversations. The release identifies turns and presentation lists. Conversation and source-speaker mappings are unavailable, so **whole turns and listeners are held out**. Source voices or conversations could recur across lists. Train on forward-list 0, test on reversed-list 1, then swap list numbers. Each listener heard one list. The 31 retained forward listeners supply training labels exclusively. The 30 retained reverse-order listeners supply test labels exclusively. They heard intact turns and could respond repeatedly. A tap on a short clip or a decision to take the floor requires separate validation. [Study](https://aclanthology.org/2024.findings-emnlp.909/) · [Release](https://osf.io/k5pc9/)
- Before inspecting outcomes, we fixed the sampling rule, split, features, and budgets. Scan on a 10 ms grid for 120 ms below 5% of the 2.5 s prefix’s 90th-percentile RMS, following recent speech. Take earliest nonoverlapping 3 s spans and exclude the 55 prior pilot spans. Selection uses speaker audio alone. This yielded 135 + 134 windows across all 55 turns. Each input ends at 2.5 s, with 500 ms of the same turn for scoring. Quiet intervals can include stop closures.
- Of 64 trimmed response tracks, 61 met the 70% tone-alignment criterion. Median absolute residuals on alternate accepted anchors ranged from 1.25 to 1.48 ms. Forward and reversed presentations match in turn length and to within 0.000016 in sample amplitude. We detected sustained voiced onsets in [0, 500) ms from cutoff, finding 528/4,169 positive training and 501/4,035 positive test observations. Labels are derived automatically from human microphones. The authors’ manually timed annotations are outside the release.
- The frozen English 20 Hz model sees a 2.5 s prefix cropped before resampling to 16 kHz, with a silent listener channel. Its training target anticipates a response by 500 ms. Score calibration fits logistic regression on the final logit. The augmented fit adds mean logit at 2.00–2.45 s and quiet fraction over the final 500 ms. Both use identical labels, training-fold standardization, squared-slope regularization and intercept smoothing. [Weights](https://huggingface.co/maai-kyoto/vap_bc_en) · [Method](https://aclanthology.org/2026.iwsds-1.23/)
- We simulate 500 paired acquisitions with 60 votes per training fold. Sample distinct windows uniformly, then sample votes without replacement within each window, independently across windows. RMSE pools squared errors across windows and draws. Conditional intervals resample complete evaluation turns within list 2,000 times, holding fitted predictions and listeners fixed. Acquisition spread measures sensitivity to the particular votes collected.

## Reproduce

Run `python3 analyze.py` with NumPy and SciPy. It reads [window aggregates](windows.csv) and [two pilot totals](pilot-counts.csv), and reports RMSE, Brier, rank correlation, paired differences, and detector checks. We verified that inverting all test labels leaves predictions identical. Inverting a list’s training labels also leaves predictions *on that list* identical.

For full regeneration use Python 3.12, NumPy, SciPy, requests, soundfile, PyTorch, ONNX Runtime and `maai==0.2.27`. The [manifest](sources.csv) pins public byte ranges and hashes with anonymous local filenames. Download about 2.8 GB into an external scratch directory. Extraction checks hashes, turn correspondence, and model input endpoints, then rebuilds the two CSVs.

```sh
python3 fetch.py /private/tmp/tufts-transfer-inputs
PYTHONPATH=. HF_HUB_OFFLINE=1 python3 extract.py /private/tmp/tufts-transfer-inputs
python3 analyze.py
```

## Rights

Credit Muhammad Umair, Vasanth Sarathy and Jan Ruiter, *Large Language Models Know What To Say But Not When To Speak* (2024). This adaptation selects windows, estimates response onsets, aggregates listeners, and computes model scores. The OSF metadata lists CC BY, its README lists CC BY-NC, and the deposited license specifies **CC BY-NC-SA 4.0**. The numeric derivatives follow the deposited terms for noncommercial research with attribution and share-alike. [Original paper](https://aclanthology.org/2024.findings-emnlp.909/) · [Deposited license](https://osf.io/download/sg2qk/) · [Local license](LICENSE)
