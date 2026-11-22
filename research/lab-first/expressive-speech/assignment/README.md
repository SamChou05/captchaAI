# A 92% listener match depends on which experts supply the key

**The apparent human advantage is insufficient to justify this gate.** A visitor hears an acted synthetic line and taps *absent*, *mild* or *clear* for an expression such as amusement. Suppose two agreeing experts supply a broad key (present vs absent), and a third person answers. On a favorable split of the published experts, the third listener matched 68 of 74 keys in expectation (91.9%). The study ordered additional reviews based on earlier answers. The published rows omit who listened first. In the full 448-clip short cohort, even granting every missing result its most favorable answer, achieving 91.9% requires at least **78** originally split panels to have received an extra review. That is **32.0%** of all initially split panels at that boundary.

## What we could verify

Six experts with psychology degrees rated the presence and strength of a named expression in synthetic voices. The authors report a third listener for two positive initial judgments and supplementary random reviews. We checked all **12,600** clip–style records against the three original Parquet shards. The public expert lists are all sorted by anonymous ID. The repository history contains the initial commit and one dataset upload. A fixed initial pair within each named style is impossible for all 42 styles. Each style has recorded panels whose membership makes that assignment impossible. The same holds for all 126 consecutive blocks of 100 rows. No chronology or primary/secondary reviewer indicator appears in the public rows. [Study, §3.3 and Table 4](https://arxiv.org/html/2506.09827v2) · [Public source](https://huggingface.co/datasets/t1a5anu-anon/emonet-voice-bench/tree/c0067f7b2c1b303d77394b42c09836f7be84932c) · [History](https://huggingface.co/datasets/t1a5anu-anon/emonet-voice-bench/commits/main)

Filenames are unreliable join keys on their own. We found 179 filenames used for different audio bytes. Twenty byte-identical recordings recur and each repeat has a different target style. Exact bytes and target together are unique across the release. We joined the ratings to the source by row, checked every filename and score, and retained numerical indices for grouping. [Raw verification](source.json)

## The released panels selectively include extra listeners

| Broad agreement among recorded listeners | Two listeners total | Three or four |
|---|---:|---:|
| Everyone said absent | 169 | 956 |
| Both present and absent among answers | 4,025 | 2,758 |
| Everyone said present | 344 | 4,348 |

Regardless of rating order, **at least 85.0%** of initially absent/absent panels received additional review (956 out of at least 1,125 with that outcome at the bound). The initial pair on a unanimously absent clip must itself have been unanimously absent. Assigning any more reviewed clips to that initial outcome raises the fraction. By contrast, **at most 40.7%** of initially split panels got extra review, even allowing every mixed three- or four-listener clip to have started split. The lower bound for absent/absent exceeds the upper bound for split within **every one of the 42 styles**. The released data show substantial differential follow-up beyond a positive-agreement trigger. The source leaves scope for different batch assignments, additional filtering and nonuniform follow-up. A single assumed random follow-up rate for all other outcomes would miss this distinction. [Counts and bounds](audit.json)

## The effect of choosing which two people define success

The [companion analysis](../emonet/README.md) used the 448 clips at most three seconds long from 30 ordinary acting directions. Of those, 430 included at least one answer from each of two expert panels, IDs 1–3 and 4–6. Two from the first panel agreed on 74 items. On those, an expert from the second panel agreed 91.9% of the time. Twenty-nine successes came from clips rated by experts 1, 2 and 4. On the 63 short clips with exactly those experts, changing the two who supply the key gives the following results.

| Experts supplying the key | Third expert's matches / keys | Match rate |
|---|---:|---:|
| 1 and 2 | 29/29 | 100% |
| 1 and 4 | 29/40 | 72.5% |
| 2 and 4 | 29/52 | 55.8% |

All three agree on the same 29 clips. Rotating the key pair changes how often they agree on a clip where the remaining expert dissents. Across all durations, the first ordering gives 1,417/1,417 on that panel. The underlying sampling process and rater differences can both affect this pattern. Across all 448 short clips, even assuming a fixed order of roles within each expert set leaves the third-person pass rate between 64.2% and 98.4%, depending on that order and the missing third answers. [Role rotations](roles.json)

## How favorable would the missing ordering have to be?

The 448 records include 166 definitely split pairs that stopped after two opinions and 97 mixed panels with extra opinions. We vary how many of the latter originally split. An initially split pair supplies no key. If the two agree, the key is their answer. For each possible number of supplemented splits we maximize over all admissible orders, third-listener choices and missing answers. The bounds allow different orderings for each item and each metric.

| Maximum follow-up fraction among initially split pairs | Highest possible listener match | Largest possible advantage over calibrated model |
|---|---:|---:|
| 0% | 66.7% | −11.0 pp |
| 10% | 71.2% | −4.9 pp |
| 20% | 78.0% | +4.1 pp |
| 30% | 89.1% | +13.3 pp |

The actual fraction is unknown and can reach 36.9%. To tie or beat a fixed classifier calibrated on other clips requires at least 31 supplemented splits. To reach 91.9% human agreement requires at least 78. These are separate necessary conditions, with optimistic assignments even for the 23 concordant two-listener cases whose third response is missing. Bounds describe this finite benchmark. An unbiased prospective check would reserve a third listener for every prespecified clip, irrespective of earlier answers, and expose only the first two to the key builder. Ordinary visitors, first-attempt times, skips and intensity-label utility require their own measurements.

## Reproduce

Run `python3 audit.py` and `python3 roles.py` with NumPy in this directory. `evidence.npz` supplies the numeric scores and anonymous group indices. To rebuild, first follow the [companion reproduction instructions](../REPRODUCE.md). Run `extract.py PATH_TO_EMONET_SCRATCH` using its `short.npz`, source metadata, scripts and parent directory. `verify_source.py PATH_TO_EMONET_SCRATCH` checks all the raw rows, original audio hashes and the [LAION metadata join](https://huggingface.co/laion/voiceclap-commercial-attribute-heads/tree/41fbd4050fb670c34453d99b3fdae7e8513667/bench/emonet). Source verification needs PyArrow. We reproduced both reports from the archive, checked the conditional bounds against exhaustive enumeration on 40 small simulated cohorts, and matched the independent companion calculation’s unconditional bounds for every judge and both duration limits.
