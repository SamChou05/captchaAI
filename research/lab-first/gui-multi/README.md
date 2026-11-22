# Which other click works?

**Decision.** A desktop agent team can use a one-tap judgment to find otherwise uncredited next actions in its evaluation set. Accepted alternatives changed the score by about one percentage point in this study. The most promising collection unit is a disagreement on a specific screen. A broad collection of alternative clicks has weak evidence of improving a trained agent. The verification step needs a precise definition of success.

## A real round

On AgentNetBench screen `s_e69a90a28f17d1a4_18.png`, the Google apps grid is open. One Gmail icon is inside it. A separate Gmail link is in the top bar. The recorded click is in the grid and the annotators supplied the top-bar link as an acceptable alternative. Show both highlighted and ask **“Which click opens Gmail?”** One tap selects **A, B, both, neither, or unsure**. The extracted subgoal fits this screen. The original workflow includes several additional goals. The recorded coordinates in units of screen width and height are (0.8271, 0.5296) and (0.854, 0.182). The abbreviated prompt and response format are proposed. A “both” vote nominates a candidate for checking in a cloned state before adding it to a scoring key. Example record `{"item":"s_e69a90a28f17d1a4_18","goal":"Open Gmail","choice":"both"}` illustrates the annotation. First-time human performance and duration remain unmeasured. [Public archive](https://huggingface.co/datasets/xlangai/AgentNetBench/tree/4b7e03a4bcfefc466117310fb095f13ac5e57132)

## Actual lab use

The University of Hong Kong's XLANG Lab, Moonshot AI and collaborators manually supplied alternative actions for AgentNetBench, 100 Windows/macOS workflows spanning native apps and websites. Its evaluator scores each reference and takes the best match. The manual annotation includes bounding boxes and alternative action sequences. It predates this proposed tap. The authors used the data to compare computer-use agents, with a supplementary study of correlation with online task success. The demonstration establishes actual evaluation use. Per-tap time, procurement and the benefit of purchasing new labels remain unknown. [Project](https://opencua.xlang.ai/) · [Paper, Appendix B](https://arxiv.org/html/2508.09123v3) · [Evaluator](https://github.com/xlang-ai/OpenCUA/blob/dfc91ba89f700d10f26ec50362d308571482ab8b/evaluation/agentnetbench/run.py#L184)

Zhejiang University and Geely's October 2026 study directly examined whether two controls produce the same result. Their blind ScreenSpot-v2 audit found **one distinct equivalent control in 111 rejected desktop units** (105 judged incorrect, five uncertain). On web screens, 12 of 145 were distinct equivalent controls, eight more hit the original control beyond the box, and six were uncertain. Two independent reviewers agreed on 59 of 60 pooled audit units across three broad categories. The authors estimate 0.2–1.8 points of score correction across models and three close ranking reversals whose intervals all include zero. In a separate matched three-seed training ablation, replacing a one-box reward with an automatically mapped outcome reward changed mean accuracy by −0.18 points on held-out Gitea, +0.06 on Oscar, −0.08 on ScreenSpot-v2, and +0.23 on Mind2Web. This tests reward coverage, with human review in the evaluation audit. The paper describes a release, but I could locate only the aggregate tables and examples in its linked materials and arXiv source. The experiment below uses a separately accessible archive. [Right Click, Wrong Box, Tables 4–5 and Appendix C](https://arxiv.org/html/2610.36831v1)

## Fixed predictions and keys

AgentNetBench contains 1,208 recorded states. I isolated the 850 whose original action is one left click. There are 45 states with an explicit alternative left click (34 nonoverlapping with the original target), plus 14 further states with multiple overlapping boxes attached to the primary action. The primary comparison keeps **all** boxes within the demonstrated action and adds the separately annotated option. This is a controlled deletion of labels from one release. The conditions represent two scoring policies. The alternatives include other routes through an application. For example, searching for an elephant and browsing the Animals category both advance an image insertion workflow. Accept and Decline on a cookie prompt also appear as acceptable alternatives to advance a workflow, although their consent effects differ. The released key captures the authors' judgment of task progress. Functional equivalence requires a more specific question or execution check.

I generated new predictions locally with frozen 4-bit Qwen3.5-9B and GUI-Owl-1.5-2B-Instruct, using identical English prompts, current screenshot at up to 786,432 pixels, full task goal, and up to five *past* low-level actions. The current intended action, target markings, future, and key were hidden. Each model returned one normalized coordinate with greedy decoding. Training-set overlap with this public benchmark is unknown. No parameter fitting took place. Qwen ran on 59 states with multiple boxes and a uniform random sample of 100 of the 791 single-box states, seed 6315. GUI-Owl ran on the 59. Unparsed clicks scored zero (Qwen 4/159, GUI-Owl 0/59). For all 805 states lacking an explicit alternative, the key change has exactly zero effect regardless of prediction. Thus the **difference** across all 850 single-click steps is exact for this intervention, although absolute performance across all 850 was not measured. These are results in a restricted left-click setting, with our prompts and model versions. [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B) · [GUI-Owl](https://huggingface.co/mPLUG/GUI-Owl-1.5-2B-Instruct)

| Fixed actor | Hits on 45 affected states, primary → expanded | Disjoint rescues | Box hit-rate change over 850, pp [95% CI] | Official soft-score change, pp |
|---|---:|---:|---:|---:|
| Qwen3.5-9B | 13 → 21 | 4 | +0.94 [0.36, 1.60] | +1.00 |
| GUI-Owl-1.5-2B | 11 → 17 | 3 | +0.71 [0.12, 1.41] | +0.69 |

Intervals resample the 100 workflows as clusters, 5,000 draws. They describe workflow composition conditional on fixed predictions and labels. The scripts reproduce the official evaluator's partial credit for near misses. I checked its values against the authors' code on all 214 parsed predictions. The lift is in recorded credit for an unchanged action. Execution success and model training gains are separate outcomes. [Official scoring function](https://github.com/xlang-ai/OpenCUA/blob/dfc91ba89f700d10f26ec50362d308571482ab8b/evaluation/agentnetbench/eval.py#L123)

## Human-supplied target compared with one model proposal

I marked the primary control and prompted Qwen for one different useful click. On the 45 known alternatives, its proposal landed in the published additional box 10 times, including 5/34 disjoint boxes. The authors' additional coordinates fall inside their own extra boxes 43/45 times, including 33/34 disjoint boxes. This checks geometry and illustrates how often the proposer rediscovers a particular annotated control. The human point and box come from the same record. Treating them as independent human accuracy would overstate the evidence. The model may also find other valid actions beyond this key.

**Independent actor comparison.** Give the model proposer the entire additional box whenever its one proposed point lands inside it. Even with this generous conversion, it covers only **3 of the 6** once-rejected GUI-Owl hits (1 of 3 disjoint rescues). For Qwen's own clicks it covers 6 of 8 (3 of 4 disjoint). This measures coverage against the known key under an ideal validation step. A lab considering collection could compare the remaining three GUI-Owl hits with the cost of manual adjudication.

**Equal one-point budget.** Replace the extra rectangle with just the published human point or Qwen's proposed point. Use the official normalized full-credit radius of 0.01√2 and its exponential distance decay. The human point and model point each restore full credit for **2 of 6** GUI-Owl box rescues, and **3 of 8** Qwen rescues. On the 45 affected states, the human point reduces absolute error in reconstructing the reference soft score by 5.25 points relative to an automatic point for GUI-Owl [−1.91, 13.01], and by 15.84 for Qwen [6.48, 25.92]. The reference includes the authors' points, which favors the human proxy, and Qwen is also the proposer. A judgment on the model’s actual click avoids having to infer the extent of a control from a coordinate.

## Conditional review

The paired-ring Qwen prompt, with the primary action identified as valid, returned NO for every tested click, including all 34 positive alternative controls. I then tested a second verifier design, presenting just the proposed click in the full screenshot and a magnified crop, requesting a 0–9 usefulness rating from the same model. The rating averages the model’s first-token digit distribution after a short answer prefix. A sanity check showed the model would otherwise begin some replies with prose. This exploratory change alters both the view and question. Its midpoint is 4.5. The model rated 33/34 disjoint alternative centers and 32/34 primary centers above midpoint. These accepted examples test sensitivity. Specificity depends on the responses to invalid alternatives.

Among 44 GUI-Owl clicks outside the primary boxes on the 59 enriched states, the 11 highest-rated included **4 of the 6** known rescues (36% yield versus 14% for random review). At the scale midpoint the verifier approved all six and 30 other clicks outside the expanded key. Those 30 require adjudication. The public key may be incomplete. The 59-state selection relies on pre-existing alternatives, so the 36% yield is conditional on an enriched set. This supports trying a verifier as a queue for human review, with explicit per-item validation before changing a score.

For a broader estimate, the Qwen actor produced 82 parsed clicks outside the primary boxes in the 159-item sample. Weight the 100 sampled single-box controls by 791/100 and the 59 multi-box cases by one. At the top quarter of this weighted queue the verifier recovered 4 of the 8 known additional hits, implying 3.85 known hits per 100 reviewed versus 2.04 per 100 for random review. This estimate uses the same model for acting and judging, and represents only eight positives. Review scores identify candidates for adjudication. The denominator and the yield change substantially with case selection.

The next decisive study would use fresh logged agent errors with consent, compare randomly sampled and verifier-prioritized screens, and present the same shortened goal to first-time people and a strong vision model. Execute both actions from matched states against an explicit outcome criterion. Track how often each reviewer uniquely discovers a valid duplicate and how often a revised key changes the ranking of a separate held-out agent. The existing evidence leaves human speed, comparative adjudication accuracy, and willingness to pay unresolved.

## Reproduce

The scripts and scalar predictions are local. The source archive contains the original screenshots and task context. Its SHA-256 is checked by fetch.py. The zip bundle contains scripts, numerical traces and the study record. Run these commands from the extracted directory with Python 3.12, requests and NumPy.

```sh
PYTHONPATH=. python3 fetch.py
PYTHONPATH=. python3 analyze.py
```

To rerun inference, start in a fresh directory with the scripts and downloaded archive. Use Apple Silicon, mlx 0.32.4, mlx-vlm 0.7.12, transformers 5.23.0 and Pillow 13.0.0. Traces resume by image ID and mode. Download the pinned public 4-bit conversions into directories of your choice. I verified all model/tokenizer files against their published hashes. The following commands use local assets throughout inference.

```sh
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir .work/qwen
hf download clinan/GUI-Owl-1.5-2B-Instruct-MLX-4bit --revision b5abdb63226e41d72763fcac1d7ae76e12d1f132 --local-dir .work/owl
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=.
python3 infer.py .work/qwen
python3 infer.py .work/owl actor --multi-only --output owl.jsonl
python3 infer.py .work/qwen verify reference --multi-only --output owl.jsonl
python3 zoom.py .work/qwen
python3 zoom.py .work/qwen qwen
python3 analyze.py
```
