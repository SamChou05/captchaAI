# Can one choice help a lab keep a storyboard consistent?

**The strongest use we found is choosing between drafts for a particular story.** Show a reference panel and two possible next panels. Ask “Which picture fits this series better?” The choice can guide subsequent selections between the same drafts. In a replay of published human rankings, an earlier choice about different panels from the same story predicted later preferences. Its added value over an evaluator that could inspect both scenes was uncertain. For a general-purpose reward model, 64 human comparisons across unrelated stories performed worse than equivalent comparisons from a modern model.

## What the lab actually used

Xi’an Jiaotong University’s MOEKLINNS Lab generated four storyboards per prompt from different FLUX.1-dev seeds. The team asked trained annotators to rank four panels by how consistently they preserved a reference’s style, logic and identity. Six annotators handled 33,984 ranking tasks. The team converted rankings to binary consistency labels, added manually checked edits and GPT-5 explanations, trained PaCo-Reward, then used that reward during reinforcement learning. On GEdit-Bench’s EN-I split, the reported FLUX.1-Kontext overall score rose from 6.143 to 6.636. This demonstrates a use for consistency judgments in a generator-training pipeline. The experiment combines several interventions, leaving the specific contribution of one human vote unresolved. The appendix describes voting and excluding ties for binary labels. The public ranking file has one final order per question, with no individual votes, rater IDs or times. [PaCo-RL, §§3 and 5, Table 4 and Appendix 11](https://arxiv.org/html/2512.04784v1) · [Released rank data](https://huggingface.co/datasets/X-GenGroup/ConsistencyRank-Bench/tree/dc7c67479f954c15d0e59dffc75c904eed4074a1)

Krea independently reports using in-house preference judgments for DPO after reinforcement learning, including fine facial identity under changes in pose. This is a direct industry use with a narrower target. The PaCo benchmark here contains 12 character-generation folders, 82 instruction folders, 25 process folders, ten story folders and seven design-style folders. The Krea report gives no count or measured gain specific to the isolated human identity labels. [Krea 3, preference optimization](https://www.krea.ai/blog/krea-3-technical-report) · [Separate identity study](../identity/)

## A prior label from the same story

Think of an editor choosing which of two illustrated drafts matches an established character. They have already chosen between panels from those drafts on one page. Can that single preference help choose a panel for a different page? We found 91 stories with 2,506 target questions and 4,472 compatible combinations of earlier and target questions. Each combination shares the four original generated grids and the reference draft. The two questions have **zero panel images in common**. We exclude the option produced in the same grid as the reference. For each of the three possible pairs of remaining drafts, we score using one earlier preference for precisely those two drafts. We extracted the binary choices from full rankings, so a participant seeing just two candidates could respond differently. The labels have no timestamps. “Earlier” and “later” here describe an experimental ordering.

| Prediction of the archived preference on the target page | Accuracy | With one earlier human choice |
| --- | ---: | ---: |
| Learned from image similarities and draft indices, all 91 stories | 60.97% | **67.33%** |
| Visual features and three Codex readings, 72 sampled stories | 67.13% | **75.00%** |
| Same strong comparison, 13 previously reserved test stories | 74.36% | **71.79%** |

The first two rows use five-fold cross-validation grouped by theme. Each predictor was calibrated on the ranked responses from other stories. The added tap is for a new story. The first row averages over eligible combinations of earlier and target questions within each folder, then across folders. The gain over visual features alone is **6.36 percentage points [1.72, 10.74]**. For the stronger comparison, we had independent Codex readers rank the two scenes separately and a further reader inspect them together, with matching drafts aligned and column order shuffled. Adding a human choice to those predictions gave +7.87 points [0.00, 15.77] on one split. Across 100 new partitions of the same themes the mean gain was **+5.31 points [−1.37, 11.85]**. On the 13 reserved stories it was **−2.56 [−15.38, 10.26]**. Adding the released specialist as another feature gave a similar mean increment of +5.42 points [−1.24, 12.16] across the 100 partitions. The uncertainty and dependence on the split warrant a fresh test. The 72-case panel has 70 unique theme texts. Its 216 comparisons are dependent within a story. Giving one earlier judgment per target comparison would cost three taps to cover all three possible duels.

**The earlier label carries information about the reference.** In 88 stories, we could keep the earlier options, subject and panel position fixed and substitute a reference panel from the fourth draft. One earlier label agreed with the target preference 66.00% with the appropriate reference and 59.23% with the substituted reference (+6.77 points [0.15, 13.31]). On the 72-case panel, using the earlier human label alone predicted 160/216 target choices, compared with 131/216 for the model’s choice on those exact earlier images and 144/216 for the model viewing both pages. A recurring preference for a particular style could persist within one annotator. Rater identity and original display order are unavailable. The generated grid and topic deliberately recur.

**Targeting disagreement has an uncertain advantage.** Codex and DINOv3 disagree on 67 of 216 earlier comparisons. In the 100-partition check, requesting the human response on these 67 raises target agreement by 8.09 points [−2.21, 17.24] on the selected comparisons. Across all comparisons it adds 2.51 points [−0.58, 5.57] and exceeds requesting the same number of uniformly selected labels by 0.86 points [−2.17, 3.86]. The selection rule uses only the models’ earlier judgments. Their disagreement is an indication that a choice may be ambiguous. It supplies no independent answer key.

## Across new stories

The primary split hashes the literal theme text. Training has 1,736 questions across 74 folders, development 711 across 28, and test 689 across 34. Four theme names recur across folders, giving 132 distinct theme names in total. We chose DINOv3 from ten frozen encoders using the development labels. The learner combines ten reference–candidate similarities, scaled by the standard deviation of their within-question differences on training images. We fit ridge regression with penalty 10 to a randomly chosen pair’s order as recorded in the ranking. We average 100 matched samples of training questions. Scores average questions within each folder then equally across folders. Each new task asks which of two independently generated candidate panels better matches a reference.

| Label or baseline | Agreement on the 689 test questions’ pairwise choices |
| --- | ---: |
| Frozen DINOv3 | 61.13% |
| Equal blend of ten frozen similarities | 64.19% |
| 16 / 64 / 256 human choices inferred from ranks | 56.03% / 58.89% / 60.80% |
| 64 DINOv3 choices on identical pairs | 60.68% |
| 64 full human ranks | 59.99% |

At 64 labels, the difference against direct DINOv3 was −2.23 points [−7.08, 2.08] and against the equal blend was −5.30 [−8.51, −2.47]. For a matched teacher test we sampled one question in each of 136 folders. Three blinded Codex readers ranked randomized options on the sampled questions, one reader per question. Each saw a reference and four 218-pixel candidate thumbnails. The joint reader saw 216-pixel images from both scenes and ranked the three independent alternatives. The original human interface dimensions are unspecified. We ran the published **PaCo-Reward-7B** in BF16 on all 544 reference–candidate pairs at native resolution, scoring its first-token conditional probability of Yes. This is the reasoning-trained checkpoint. The authors also report a Fast variant, whose weights we could not locate. [Published checkpoint](https://huggingface.co/X-GenGroup/PaCo-Reward-7B/tree/8c52d86cdfb26e2d5398903328b3a0fa8ac22438) · [Official evaluation prompt](https://github.com/X-GenGroup/PaCo-RL/blob/08caac6f22c174e2c71019d2a4481abf9ad313d2/PaCo-Reward/evaluation/Consistency_Rank/consistency_scorer_vllm.py#L134)

| Teacher | Direct, 136 questions | Student trained on 64 choices, tested on 689 questions |
| --- | ---: | ---: |
| Archived human rankings | Reference | 58.22% |
| Codex | 70.83% | **61.70%** |
| Released PaCo-Reward-7B | 63.97% | 56.99% |
| DINOv3 | 63.24% | 59.83% |

Here each draw samples 64 of the 74 training-panel cases and one comparison per case. Human-minus-Codex is **−3.48 points [−6.09, −1.12]**. Human-minus-PaCo is +1.23 [−1.02, 3.60]. The full study uses a small linear learner and 34 test folders. Intervals resample test folders 5,000 times conditional on the fits, examples and recorded votes. The within-story analysis resamples whole theme groups. [Recorded model rankings](readings.csv) · [Specialist predictions](specialist.jsonl)

## What the source split reveals

The source has a strong generation shortcut. The reference and one option came from the same generated grid. That option wins **2,204/3,136** full rankings. The main comparisons remove it after the original rankings were made. The secondary results include all four options. If same-grid membership served as a sole check, about 30% of archived top choices would fail it. On the 136 matched questions, that key accepts **88/136** human top ranks and **92/136** blinded Codex top ranks. The original question asked about consistency, so this is a retrospective check. With only one accepted option, every successful tap would give the same answer the generator already knows.

The specialist’s released training set overlaps the published rank benchmark. SHA-256 matches **1,869 of 1,886** distinct benchmark panel files to the 43,943 consistency pairs in the reasoning-augmented training split. All five pictures match training images in 3,126/3,136 questions. Of 12,544 reference–candidate edges, **3,374** appear in the same order in training, rising to **7,896** including reversed roles. Directly reusing released binary training judgments gives 74.48% pairwise agreement in our independent-option test as a diagnostic. The training recipe explicitly names this data. This limits what the specialist’s benchmark can establish about new images. Our small students hold out entire themes from their own supervised fits. Pretraining exposure of the generalist is unknown. [Training manifest](https://huggingface.co/datasets/X-GenGroup/PaCo-Dataset/tree/87520dde2713277912fb95a82ad9f451b8430930/consistency_reward_cot) · [Specialist training configuration](https://github.com/X-GenGroup/PaCo-RL/blob/08caac6f22c174e2c71019d2a4481abf9ad313d2/PaCo-Reward/config/paco_reward_lora.yaml)

**Next informative test.** Generate several new four-panel drafts for each of a set of briefs. A consenting person sees a reference and two candidates and taps the better match, with options for equivalent and unsure. Independent viewers judge candidates from the same drafts at disjoint panel positions. Record first-attempt time and skips before feedback and vary the order of the two options. Test whether the first person’s tap improves agreement with the independent viewers over a model with access to both pages. This tests the particular production decision that showed a signal. The general reward-training and website verification claims remain open.

## Reproduction

The compact archive contains numeric similarities, ranks, identifiers, overlap flags and model predictions. Run the following from this folder with NumPy to score the evidence offline.

```sh
python3 -B compare.py
python3 -B story.py
```

For a full rebuild use Python 3.12, the packages from the [frozen-encoder setup](../../material-choice/README.md#reproduction) and [DreamSim setup](../../material-choice/perceptual.md#interpretation-and-reproduction), and the Hugging Face CLI. Choose an external directory `study_dir` with space for images, encoders and the 16.6 GB BF16 model. The dataset cards and specialist specify [Apache 2.0](../../joystick/pilot/Apache-2.0). The numeric bank adapts the published ranks and records the features computed from their panels. The encoder checkpoints have separate terms. The inspection scripts keep all downloaded model weights and image files in the external directory. The source URLs here pin the same revisions used for the analysis.

```sh
hf download X-GenGroup/ConsistencyRank-Bench --repo-type dataset --revision dc7c67479f954c15d0e59dffc75c904eed4074a1 --local-dir "$study_dir/bench"
hf download X-GenGroup/PaCo-Dataset --repo-type dataset --revision 87520dde2713277912fb95a82ad9f451b8430930 --include consistency_reward_cot/train.json images/consistency_reward_001.tar.gz --local-dir "$study_dir/paco"
python3 -B bank.py "$study_dir" "$study_dir/affinities" "$study_dir/bank.npz" --models "$study_dir/encoders"
hf download X-GenGroup/PaCo-Reward-7B --revision 8c52d86cdfb26e2d5398903328b3a0fa8ac22438 --local-dir "$study_dir/model"
python3 -B specialist.py "$study_dir" "$study_dir/model" "$study_dir/scores.jsonl" --device mps
python3 -B compare.py --bank "$study_dir/bank.npz" --specialist "$study_dir/scores.jsonl"
python3 -B packets.py "$study_dir" "$study_dir/panel"
python3 -B packets.py "$study_dir" "$study_dir/others" --extra
python3 -B packets.py "$study_dir" "$study_dir/context" --context
```

Use one fresh model context per numbered packet folder. Give it only the instructions in that folder and whole sheets in numeric order. Each writes `answers.csv` there. Run `python3 -B packets.py "$study_dir/panel" output.csv --collect` to join ranks to original choices. The three collections correspond to [primary](readings.csv), [disjoint](other-panels.csv) and [joint-context](context.csv) readings. The Codex model snapshots are unrecorded. Readers knew the research topic and had unrestricted inspection time. The specialist used Transformers 4.57.6 and torch 2.15.0 on Apple MPS. We verified the original inputs by SHA-256. A fresh extraction of every image feature using all ten frozen encoders reproduced the complete numeric bank byte for byte. An independent enumeration of the 10,648 wrong-reference comparisons confirmed both agreement rates. All 98 packet files, including 39 from the original reader packets, regenerated byte-for-byte. Independent reconstruction from the source ranking order confirmed the 160/131/144 counts over 216 comparisons. The primary scorer exactly reproduced the earlier full-bank and independent-option scores for all ten encoders and three budgets. A separate run reproduced native specialist logits on the first 24 reference–candidate comparisons.
