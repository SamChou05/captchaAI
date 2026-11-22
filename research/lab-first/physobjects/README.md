# Can a tap teach a robot which object to pick?

**Stanford, Google DeepMind and Princeton paid people to answer exactly this kind of question.** Two photos highlight ordinary objects. The visitor chooses the heavier item, the one that would break more easily, or the one that would bend more easily. In the researchers’ experiment, training a vision model on physical properties improved a planner’s choices on real robot tasks from **4/10 to 9/10**. The study ensured the robot executed each selected movement successfully, isolating the quality of the plan. In our test, a current model chose the crowd-preferred side on **100 of 112** clear comparisons. Training with 64 fresh human labels per property gave little improvement over using model labels, including on objects weighed with a scale. [Original project and videos](https://iliad.stanford.edu/pg-vlm/) · [Paper](https://arxiv.org/abs/2309.02561) · [Our results](result.json)

## What the lab bought

A worker saw two ordinary objects outlined in their surroundings, with their names underneath. For fragility, they chose the object they would handle more carefully to avoid breaking it. The interface had **Left**, **Right**, **Equal** and **Unclear**, plus a back button. For mass, the worker included the contents of containers. For deformability, they compared the force needed to change the shape without breaking the object. The record links the two image regions, the property and the response. These are physical judgments inferred from sight. The source images carry no corresponding scale reading or measurement of breaking force. [Annotation interface and definitions](https://iliad.stanford.edu/pg-vlm/appendix/appendix.pdf)

The team hired **573 Prolific workers** and paid an average $15.50/hour. Each job covered 250 judgments of one concept, including 25 attention checks. The authors report 20–30 minutes per job, equivalent to **4.8–7.2 seconds per item averaged over a batch**. Each comparison has three responses. The release supplies the votes without the individual worker IDs, times or retry history. First-time ease, latency, abandonment and enjoyment remain open. In our test subset, **29.7%** of votes were equal and **3.0%** unclear. [Methods, §III](https://arxiv.org/abs/2309.02561) · [Worker protocol, Appendix B](https://iliad.stanford.edu/pg-vlm/appendix/appendix.pdf)

The researchers combined **39,600 crowd annotations and 417,000 automatic annotations** across properties. They constructed the automatic comparisons by defining categories with high and low values for a property. The vision model learns a score per object, training it to assign higher scores to objects people chose. For example, given a request to bring the lighter item, a planner can call this score for the visible objects. Across eight main concepts, the original base model achieved 66.2%, the model trained on crowd annotations alone 87.4%, and the mixed model 87.5%. Across 51 tasks in eight real scenes, plan accuracy rose from 56.9% to 88.2%. The robot result used ten tasks in two scenes. This demonstrates supervised preference learning with a downstream planning benefit. The original ablation isolates the addition of automatic labels to human data. The marginal value of human labels over an otherwise identical automatically trained model remained an open comparison. [Paper, Tables II, V and VII](https://arxiv.org/abs/2309.02561) · [Training ablations, Table XXI](https://iliad.stanford.edu/pg-vlm/appendix/appendix.pdf) · [Released model](https://huggingface.co/bidiptas/PG-InstructBLIP)

## Can a current model supply the same judgments?

We recovered the exact photographs and three votes on each pair. We used the published test split, with 165 pairs after restricting the sample to ordinary household objects. Each individual person’s answer can serve as a target. We compared another worker’s vote and a blinded Codex judgment against that target. A simple prior assigns estimated mass or physical-property bins using category names alone. The final column is the paper’s easier evaluation format, restricted to cases where two or more people picked a definite side, and always chooses a side.

| Property | Pairs | Person agrees with another person | Category prior agrees with a person | Codex agrees with a person | Codex agrees with definite majority |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heavier | 51 | 68.6% | 64.7% | 70.6% | 35/40 |
| Breaks more easily | 52 | 67.9% | 71.2% | 73.7% | 28/32 |
| Changes shape more easily | 62 | 66.1% | 73.1% | 71.5% | 37/40 |
| Total | 165 | 67.5% | 69.9% | 71.9% | 100/112 |

Many pairs can be judged by the object names alone. On **54 same-category pairs**, a person agreed with another person 67.9% of the time and always saying “Equal” reached 68.5%. On the **38 pairs where Codex and the category prior disagreed**, another person and Codex both predicted a worker’s vote 43.9% of the time. The challenging comparisons showed substantial uncertainty among human raters. The source asks for a physical property, and the people and models are estimating it from the same visual evidence.

## Do 64 human comparisons improve the model?

For each property we sampled 64 training pairs, with both category names, the physical object IDs and photos disjoint from that property’s test set. A small classifier learns to combine Codex, local Qwen visual and category-only scores and the category prior. Each training draw uses one of the three workers’ responses per pair. The matched controls use a model decision on the same pairs. We average 100 draws of individual votes. The measured outcome is agreement with an individual worker on an unseen test object. [Study plan](PLAN.md) · [Metrics and intervals](result.json)

| Training labels for the same classifier | Agreement on 165 pairs |
| --- | ---: |
| One real vote per training pair | 72.6% |
| Codex label per training pair | 72.3% |
| Averaged probabilities from automated judges | 74.7% |
| All three real votes per training pair | 72.5% |

The one-vote difference against Codex labels is **+0.3 percentage points**. The 95% interval is [−1.4, +1.9] when resampling pairs and [−3.0, +3.2] when resampling object IDs to account for their reuse. In a second model using only cheap inputs at inference, human training reached 69.9% versus 70.7% from Codex labels. A model supplied with **one actual vote on the current pair** reached 73.7% on the remaining raters, versus 74.7% for the strongest synthetic control. This is a separate test of same-item audience prediction.

Human labels improved the estimated probabilities of the four responses. A richer classifier using one human vote on each training pair achieved Brier score 0.401, with lower scores indicating better forecasts. It scored 0.437 with Codex labels and 0.412 when trained on existing human labels for the other two properties. The difference against those older labels was uncertain [−0.059, +0.044] under the object bootstrap. This points to a use for learning how often people are uncertain or perceive a tie. The evidence for more accurate physical decisions is weaker.

## Does it pick the object that actually weighs more?

An independent research team weighed 56 household objects on a scale. We used 47 ordinary items from that release and drew 96 random pairs, choosing one photo per object. The current reader saw the image and name. We applied the selector trained on the 64 PhysObjects mass comparisons directly to these objects. The target was the higher scale reading. The original study’s four human participants also received dimensions and a weight reference during their estimation study. We located their published aggregate results and used the machine-readable measured weights for this comparison. [Image2mass paper](https://proceedings.mlr.press/v78/standley17a.html) · [Original data and predictions](https://github.com/tstandley/image2mass)

| Decision on 96 pairs | Accuracy against scale |
| --- | ---: |
| Typical mass from category name | 72.4% |
| Original image2mass model with dimensions | 72.9% |
| Blinded Codex | 76.0% |
| Combined automated judges | 77.1% |
| Classifier trained with 64 human comparisons | 76.2% |
| Same classifier trained with 64 Codex labels | 76.0% |

For objects within a factor of 1.5 in weight, Codex chose correctly **11/25** times. On pairs farther apart, it chose correctly **62/71** times. Across all 96 pairs, the human-trained classifier’s advantage over using matched Codex labels was **+0.11 points** [−0.21, +0.97] when resampling physical objects. The available scale labels permit an objective test on these photos. Whether ordinary people can do better on the close pairs using the same information remains open.

**Decision** — Keep the task as a concrete paid use for one-tap physical judgments. Deprioritize it as a CAPTCHA candidate. Modern models match the aggregate human judgments on the clear pairs, and further human labels provided little measured improvement in object selection on these benchmarks. A useful next experiment would compare first-time participants and a current model on the same pairs with independent scale readings, especially where a second view or visible handling provides evidence about the contents. Measure actual time and skips alongside correct selections. [Reproduction and limitations](METHODS.md)
