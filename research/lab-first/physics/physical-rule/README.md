# What should a viewer rate about a generated clip?

**For a video lab I would test a one-tap overall rating of physical plausibility.** The visitor watches one clip and answers “Did the movement make sense?” on a five-point scale. NVIDIA already uses an overall rating to teach a model which generated clips to prefer. The yes/no alternative asks about one specific claim, such as whether someone moves across a plaza. In our sample the same short claim usually holds for both competing clips. Acquiring 128 such labels gave a weak signal for choosing the better output. A new test with individual votes is underway to check how much one person can contribute.

## What a lab has demonstrated

VideoPhy-2 had three people assess each generated video. In Figure 19 each person watches the clip, answers three separate statements with Yes, No or Cannot be determined, gives an overall 1–5 physical commonsense rating, then has space to describe another violation. A model proposed the statements after captioning the clip. The paper reports paying $3,515 for the training collection across tasks. Its authors trained a video-language evaluator with the rule and overall labels. The public rule labels are majorities, and the overall ratings are rounded means. **128 aggregate ratings represent 384 original responses to the relevant question**, with additional questions in the original session. The archive supplies no per-person answers or response times. [Original form, Figure 19](https://arxiv.org/pdf/2503.06800#page=27) · [Training records](https://huggingface.co/datasets/videophysics/videophy2_train) · [Test records](https://huggingface.co/datasets/videophysics/videophy2_test)

NVIDIA’s Cosmos Lab subsequently used the overall scores to train PhyProbe, a model for scoring physical consistency. In a leave-one-dataset-out ablation, including VideoPhy-2 improved accuracy from **58.3% to 66.1%** on 1,280 non-tied comparisons between videos generated for the same test prompt. Including it also raised ranking accuracy on VideoFeedback2 from 69.5% to 75.2%, with that dataset’s training portion present in both arms. The ablation tests adding the whole source of ratings. Its size, the mix of training examples and the label source all enter the comparison. An automatic replacement on the same clips would isolate the contribution of human judgment more closely. These results concern an evaluator’s decisions. [NVIDIA study, Table 9](https://arxiv.org/html/2609.38377v2#A1.T9) · [Project](https://research.nvidia.com/labs/cosmos-lab/phyprobe/)

## Matched test of the two questions

We froze 128 training clips and 96 pairs of test clips from the public VideoPhy-2 release. Each test pair has the same caption and the exact same human-assessed statement of 3–10 words across two different generators. Captions, clips and statements are disjoint between train and test. Matching statement text is restrictive because statements were generated separately for each video. We selected ordinary visible actions and objects before inspecting outcomes. The sample excludes the Hunyuan test subset after checking statement-to-metadata correspondence. The 320 source clips last **3.2–6.1 seconds**, median **5.04 seconds**. The task still requires viewing the clip before the tap. [Cohort and selection](data/)

Of 192 test clips, **170** have a majority Yes, **19** No and **3** indeterminate. Of the 96 pairs, **78** have two Yes answers. Only **12** have a Yes and a No. In those 12, the clip with Yes had higher overall quality in seven, equal in four, lower in one. Across all pairs **56** differ in overall quality, including 13 with a gap of at least two points. The original overall rating follows the rule questions on the same form, so the two judgments can influence each other.

### Learning from 128 historical clips

We fit a linear predictor on a frozen representation, substituting the training labels while holding the clips and learner fixed. The decision is to keep the clip with the higher overall human score for a new prompt. The table reports successful selections out of 56, counting an automated tie as half a success. The first learner uses the probabilities returned by Qwen3.5-9B for the rule and overall questions. The second uses frozen PE-Core features, the visual backbone in NVIDIA’s PhyProbe. We ran it at a reduced 8 frames and 224 pixels for this experiment. [All training sizes and comparisons](main.json)

| Label on each of 128 clips | Qwen-derived features | PE-Core features |
|---|---:|---:|
| Human rule verdict, Yes vs other | 29 | 22 |
| Human overall score, 1–5 | 32 | 32 |
| Human overall score collapsed to high vs other | 28 | 32 |
| Blinded Codex rule verdict | 32 | 25 |
| Blinded Codex overall score, 1–5 | 32 | 28 |
| Mean of Qwen and Codex overall scores | 31 | 30 |

With Qwen-derived features, the difference between human and Codex overall labels is **0 points** (95% paired interval −10.7 to +10.7). With PE-Core features, human overall labels beat the two-model mean by **3.6 points** (−7.1 to +14.3). These intervals condition on the training set and resample test prompts. Direct Codex scores yield 32.5/56, the original lab’s published evaluator scores 31.5/56, and our reduced-resolution PhyProbe run scores 27/56. The published 66.1% result uses a broader sample and full inference settings. PhyProbe and the original evaluator had access to the full VideoPhy-2 training split. We use their learned heads as incumbent comparators on test clips. Human-versus-automatic training uses the same frozen features, with targets from Qwen and Codex.

### Detecting violations directly

Always saying Yes agrees with 170/192 published rule labels. On the **19 violations**, Qwen calls two violations, the original evaluator calls three, and Codex calls eleven. Codex also flags 18 clips judged valid. Ranking the top 20 suspected violations by the average of Codex and Qwen identifies **nine**. Fitting a new classifier on 128 human rule labels using both models’ outputs also identifies **nine**. Average precision changes from 0.382 to 0.368 (difference −0.014, interval −0.184 to +0.111). With one still frame Qwen flags eight of the true violations and makes 29 false alarms on valid clips. We would need agreement among independent people on those difficult cases to claim an advantage for a verification question. [Detection results](detect.json) · [Original evaluator](specialist/)

### Reviewing the current clip

A model fitted on other test prompts combines the human-trained specialists, Qwen, Codex and generator identity. It chooses the higher-rated output **34/56** times. Revealing the archived rule verdict on its top choice raises this to **36/56** (+3.6 points, interval −3.6 to +10.7). Revealing it on a randomly chosen candidate averages **34/56**. A simple policy of switching when Codex calls a rule violation also gets **36/56**. This is a replay with an already aggregated label on the exact output under review. [Review decisions](immediate.json)

## Reproduce

The numeric snapshot contains the 320 IDs, pair and generator identifiers, outcomes, model predictions and pooled visual kernels. Run from this directory with NumPy, SciPy and scikit-learn.

```sh
python3 assess.py study.npz
python3 detect.py study.npz
python3 review.py study.npz
```

For raw reconstruction, follow the data and specialist studies. `prepare.py` samples 17 frames over each clip, preserving aspect ratio up to 288 pixels and storing the middle frame. `qwen.py MODEL_DIR rule pc still` runs Qwen3.5-9B-4bit in MLX-VLM 0.7.12 with one answer token, normalized over the allowed options. Two blinded Codex readers each scored 160 clips from nine evenly spaced frames, with one member of each pair in each reader's packet. `features.py WEIGHTS` uses DINOv2 ViT-B/14 and PyTorch, pooling five frames resized to 168 square. The companion PhyProbe script generates PE-Core features and scores in `pp/`. `build.py` aligns all outputs by ID to create the snapshot. Missing train scores from incumbents are intentional. [VideoPhy-2 implementation](https://github.com/Hritikbansal/videophy/tree/main/VIDEOPHY2) · [Published model predictions](https://huggingface.co/datasets/videophysics/videophy2_autoeval_scores)

The learner uses a centered linear kernel with ridge penalty one. Dividing the Qwen kernel by ten corresponds to penalty ten on standardized Qwen probabilities. Pooling mean, standard deviation and maximum separately and normalizing each block gives the visual kernels. We used 20 nested draws at 32 and 64 clips and the complete 128 at the largest budget. The review model uses five prompt folds. We checked the kernel solver against scikit-learn Ridge and the weighted average precision calculation against scikit-learn with tied scores.
