# How many taps convey the beat?

**Two taps after settling into a song helped predict that listener’s rhythm. The first two taps at music onset gave little information about another listener beyond two existing trackers.** On 198 GlobalTap excerpts, an automatic selector scored **0.5693 F1** against later taps from independent listeners. Adding the first two taps recorded within three seconds scored **0.5692**, difference **−0.00008 [−0.00083, +0.00079]**. For the same person, two taps from a three-second window after ten seconds of tapping raised F1 from **0.5687 to 0.6261**. That gesture reveals the person’s chosen pulse, including whether they are following every beat or every other beat. Its cost includes the preceding ten seconds. [Cornell study](https://arxiv.org/html/2611.11137v1) · [Public taps and tracker outputs](https://github.com/williambotticelli-wells/GlobalTap)

## What labs have actually used

**NYU’s Music and Audio Research Lab, Universidad de la República and UFRJ** adapted a neural beat tracker to Uruguayan candombe. Luis Jure tapped beats and downbeats in real time and manually corrected positions afterward. Using **four 10-second annotated regions** (5 s each for fitting and 5 s for validation), the adapted tracker reached **0.973 beat F1 vs 0.159** for the original network on held-out candombe excerpts. For samba the corresponding scores were 0.917 vs 0.600. The split was by 30-second excerpts, with 10 different splits. These results document the value of choosing the culturally appropriate pulse and precisely correcting a sequence. The control was a tracker trained on other genres. The full annotations and corrections involve much more input than a brief gesture. [Original annotation process, §3.3](https://www.colibri.udelar.edu.uy/jspui/bitstream/20.500.12008/18531/1/td-mart%C3%ADn%20rocamora.pdf) · [Adaptation, §2.2 and Table 1](https://arxiv.org/html/2304.07186v1) · [Released data](https://zenodo.org/records/6533068)

**Cornell’s Computational Cognition Lab and collaborators** collected 30-second tapping sequences from 746 people on 200 excerpts from 59 countries’ music charts. They used pooled taps to construct and compare beat grids. On 198 excerpts, agreement with the crowd grid was **0.8971** for madmom and **0.8411** for Beat This!, both reproduced from the published timestamps. On a different validation collection, 130 listeners rated overlaid clicks. On 200 clips with both versions the crowd–reference difference averaged −0.01 [−0.12, +0.10] on a 1–7 scale. That validates a full pooled grid. Other labs have fine-tuned a tracker within a song using a curated 10-second prefix (GTZAN F1 0.879 → 0.917), simulating user input from annotations. Yamaha’s five-person interactive correction study gave users an answer track to hear in full first. These protocols establish uses for longer sequences. [GlobalTap](https://cococo-lab.cornell.edu/projects/globaltap/) · [Fine-tuning study, §6](https://doi.org/10.3390/electronics10131518) · [Yamaha, §6.2](https://archives.ismir.net/ismir2021/paper/000099.pdf)

## How long the gesture takes

Cornell used an audio-based method to recover tap onset times relative to the stimulus. Participants passed volume, marker and practice checks, then tapped steadily at the beat they perceived. The benchmark excerpts start 30 seconds into a track. The release contains 1,201,342 detected onsets in 23,493 retained trials, with 114–120 people per excerpt. We verified every trial count, person, time ordering and window. The timings below start at the first music sample and exclude setup. “Onset” means the beginning of the assigned excerpt for a practiced participant. Prior familiarity and first-visit completion are unknown. Warm windows start at 10 s **during ongoing tapping**. Short prefixes come from a task that continued for 30 seconds. [Collection protocol](https://arxiv.org/html/2611.11137v1) · [Raw timing definition](https://github.com/williambotticelli-wells/GlobalTap/tree/main/data/taps) · [Stimulus timing](https://github.com/williambotticelli-wells/GlobalTap/blob/main/data/SOURCES.md)

| Taps from excerpt onset | Median time | Middle 50% | Reached by 3 s | Reached by 5 s |
|---|---:|---:|---:|---:|
| 1 | 0.97 s | 0.59–1.61 s | 93.8% | 98.3% |
| 2 | 1.71 s | 1.20–2.46 s | 84.5% | 96.4% |
| 4 | 3.03 s | 2.32–4.13 s | 49.1% | 84.9% |
| 8 | 5.54 s | 4.29–7.42 s | 5.9% | 39.9% |

One tap gives a phase cue if the beat period is supplied. Two taps give one interval. Four supply three intervals. Among gestures completed within three seconds, the median initial interval matched the same person’s later median interval within a factor of 1.08 on **26.3%** of two-tap and **37.0%** of four-tap trials. Allowing half/double rates gives 33.5% and 43.1%. With the ten-second lead-in the exact-level rates rise to **58.3%** and **67.1%**. These rates condition on completing the requested count, which favors fast tappers. The corresponding fractions among all trials with a measurable later period are 22.2%, 18.2%, 56.4% and 50.1%. A separate phase analysis held madmom’s local tempo fixed. Four warm taps improved the fraction of that person’s later taps within one eighth of a beat of the estimated phase from 61.10% to 62.34%. Prediction of others changed 61.10% → 61.13%. [Timing results](results.json) · [Phase analysis](phase.json)

## Selecting a grid on new songs

We matched the public madmom and Beat This! timestamps to the individual tap sequences. Two songs lack Beat This! outputs, leaving 198. Candidates were the two original grids, plus both phases of half rate, midpoint offbeat and double rate from each grid. A nonlinear selector predicted future tap F1 from tracker identity, candidate type, tempo, regularity and agreement with the two native grids. No listener information from the test song enters the automatic selector. Trackers processed the full music excerpt, a realistic offline labeling condition. An additional ridge calibrator incorporated phase and interval agreement of the observed prefix. It fitted on inner held-out song predictions. Five outer folds held out whole chart-source countries. Three disjoint participant pools supplied training labels, prefix taps and independent evaluation, rotating roles. The same-person target uses the provider’s own later taps. Target window was 15–30 s with 70 ms one-to-one F1. Incomplete prefixes retain the automatic choice. Empty later responses score zero. Results average users within songs, then songs equally. The intervals quoted here resample source countries 5,000 times, conditional on fitted models and user pools. [Protocol and post-hoc extensions](PLAN.md)

| Input on the held-out song | F1 against another listener | F1 against the tapper |
|---|---:|---:|
| Automatic selector | 0.5693 | 0.5687 |
| First tap within 3 s | 0.5692 | 0.5687 |
| First two within 3 s | 0.5692 | 0.5735 |
| First four within 3 s | 0.5692 | 0.5748 |
| First four within 5 s | 0.5691 | 0.5861 |
| Two within 3 s after 10 s of tapping | 0.5693 | **0.6261** |
| Four within 3 s after 10 s of tapping | 0.5693 | 0.6089 |
| All taps in the first 15 s | 0.5702 | 0.6376 |
| Full 30 s | 0.5709 | Includes the target window |

The personal gain from two onset taps was **+0.0048 [0.0011, 0.0082]**, vs **+0.0574 [0.0502, 0.0644]** with the lead-in. Warm two outperformed warm four under the same deadline in part because 96.8% reached two and 74.6% reached four. Using the longest completed prefix among 1/2/4 by 3 s gave personal F1 0.5796 at onset and 0.6314 after the lead-in. On 48 songs where the native trackers differed by approximately a factor of two, two warm taps added **0.0772** for the tapper and **0.0011** for independent listeners. For example, on the retrospectively selected Mexican-chart excerpt `K7Ayxc_RaU4`, trackers chose 162 vs 81 BPM. Two warm taps moved personal F1 0.488 → 0.673. Shared F1 was 0.486 in both arms. Individual outcomes include timing preferences and motor behavior. The full-sequence comparison with other people observes the same time window and serves as a concurrent benchmark.

- **Two unmodified tracker outputs.** With just the two native candidates, other-listener F1 was 0.5681 automatically and 0.5685 after two onset taps (difference +0.0004 [−0.0020, +0.0027]). Always using madmom gave 0.5663. Beat This! gave 0.5566. In the ten-grid setting, even a hindsight choice given the evaluation panel’s later taps reached 0.5896. The much higher published 0.8971 compares a tracker to an optimized aggregate grid. [Full comparisons](results.json)
- **Multiple visitors on one song.** Sixteen people’s first two taps within 3 s added 0.0018 F1 [approximately 0, 0.0035] for other listeners. Sixteen first-15-second sequences added 0.0057 [0.0014, 0.0100]. Sixteen full concurrent traces added 0.0093 [0.0045, 0.0142]. [Pooled results](pooled.json)
- **Training for fresh songs.** A linear selector trained on 64 songs with one visitor each and two onset taps within 3 s scored 0.4896, vs 0.5582 on the same eligible songs labeled by two trackers. A full 15-second listener target yielded 0.5665, close to simply using madmom (0.5660). The sparse target used F1 on the observed tap span, favoring dense grids with one or two taps. The automatic teacher saw the full later window. These results apply to a selector using tracker summaries. Learning an audio backbone from clicks remains open. [Transfer protocol](PLAN.md) · [Transfer results](transfer.json)
- **Reference checks.** The 200 GlobalTap songs have no external expert key. On a separate validation collection we matched 163 source references with their published offsets. On 79 directly matched Ballroom expert annotations, full crowd F1 was 0.9045, madmom 0.9453 and Beat This! 0.9978. Ballroom is included in Beat This! training. On eight TapCorrect songs, original human taps matched the manually corrected key at 0.9224 vs 0.7415 for either tracker. The key was made by correcting those same taps. The first 1/2/4 original taps gave identical tracker-selection scores on those eight songs. The raw GlobalTap validation panels are outside the public tap release. This limits independent expert-key evaluation of short gestures. [Reference results](expert.json) · [Reference mapping](https://github.com/williambotticelli-wells/GlobalTap/blob/main/data/SOURCES.md) · [Beat This! training](https://github.com/CPJKU/beat_this) · [TapCorrect provenance](https://github.com/chordify/tapcorrect)

**Verdict.** A short rhythm gesture is useful when the listener’s own metrical interpretation matters and the music is already playing. For a shared reference on a new song, the clearest documented gains come from longer, corrected expert annotations or pooled tapping. New-user ease, enjoyment, direct music-generator gains from short taps and demand for additional annotations remain open.

## Reproduce

The archive stores scripts and aggregate measurements. The [pinned source downloader](fetch.py) reads the three official repository snapshots and extracts numerical records into a scratch directory. Music, demo videos and participant traces are outside this project. GlobalTap data use CC BY 4.0, TapCorrect data use CC BY-SA 4.0, and source-corpus annotations carry their individual terms. F1 scoring matched mir_eval 0.8.2 in 800 sampled comparisons. See the [GlobalTap license](GLOBALTAP-LICENSE), [TapCorrect conditions](https://github.com/chordify/tapcorrect) and [source annotations](https://github.com/CPJKU/beat_this_annotations).

Run in this folder with Python 3.12, NumPy 2.5.4, SciPy 1.18.1 and scikit-learn 1.9.1.

```sh
study=$(pwd)
scratch=$(mktemp -d)
python3 fetch.py "$scratch"
cd "$scratch"
sh "$study/run.sh"
for name in results pooled phase expert transfer; do
  cmp "$name.json" "$study/$name.json"
done
```

The existing scratch inputs are at `/private/tmp/lab-first/rhythm`. Use `fetch.py "$scratch" --local /private/tmp/lab-first/rhythm` for offline extraction. In `results.json` and `phase.json`, score pairs are ordered [independent listener, same person]. The timing vectors are [same-person exact, same-person half/double allowed, independent exact, independent half/double allowed]. The selected-song and derived timing arrays are regenerated in scratch. Song and country intervals are both available.
