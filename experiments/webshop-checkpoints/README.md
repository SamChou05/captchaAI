# Which WebShop purchases can be reached from the first search checkpoint?

Across 1,643 released human shopping sessions, the first page contained the eventual chosen product in **1,362 sessions (82.90%)**. The goal-cluster bootstrap interval was **81.05–84.71%**. Giving each of the 1,573 distinct goal groups one vote yielded 82.84%. All first pages contained ten distinct products. One session ended without a purchase and remains in the denominator. [Protocol and prior information](design.md) · [Aggregate results](results.json) · [Original human sessions and source repository](https://github.com/princeton-nlp/WebShop/tree/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd)

| Original rank cutoff | Eventual purchase inside cutoff, all 1,643 sessions | Among 777 perfect purchases |
|---|---:|---:|
| 1 | 798 (48.6%) | 464 (59.7%) |
| 2 | 1,032 (62.8%) | 563 (72.5%) |
| 4 | 1,203 (73.2%) | 636 (81.9%) |
| 8 | 1,323 (80.5%) | 680 (87.5%) |
| 10 | 1,362 (82.9%) | 697 (89.7%) |

Of the 280 completed orders missing from the first page, **197** first appeared after a change of query and **83** first appeared on a different page of the same query. First-page reach was 697/777 for perfect purchases, 631/816 for partial-credit purchases and 34/49 for zero-credit purchases. In 697/1,643 sessions (42.42%, interval 39.95–44.80%) the human obtained a perfect reward and bought a product from the first page. These counts describe the feasibility of reproducing the particular observed choice. An unchosen item could also earn full reward, and a chooser could select the right item with the wrong size or color. [Reach by recorded reward](results.json)

The human viewed an average of **1.38 of the ten first-page products**. In 447 sessions the human opened at least two distinct first-page products. Across the entire workflow, 581 sessions included at least two distinct inspected products, and 571 included a separate detail tab. In 1,073 completed orders the human selected one or more options. There were 2,223 changes of the option dictionary between adjacent views of the same product. The search result template exposes the identifier, title, image, and price. Option controls and links to description, features and reviews appear on the item page. The records show page visits and saved options. They do not identify which text the person read, counterfactual answers for unopened products, or the duration of each inspection. [Result template](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/web_agent_site/templates/results_page.html) · [Item template](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/web_agent_site/templates/item_page.html)

The feasibility check had already seen broad first-page reach, slate size, aggregate reward and option counts, and the count of sessions with multiple visited products. The registered plan disclosed that inspection. It specified the rank cutoffs, exposure categories, detailed reward strata, option transitions and clustered intervals before the main analysis. The terminal route, product, options, price factor and recomposed recorded reward agreed for all 1,642 terminal purchases. The next check uses product data independent of these recorded reward components. [Registered measurements](design.md)

## Independent grading check

**The historical fidelity gate failed.** The fixed 10,000-product mirror covered only 15 archived purchases. All 15 selected-option dictionaries were compatible with the native menus. The unchanged upstream reward function reproduced 12 of the 15 historical scores using each recorded goal, selected options and paid price. The disagreements involved two historical perfect scores and one partial score. Absolute differences were 0.90, 0.90 and 0.25. The type-reward component differed on two orders and the option component on one. All three title-similarity values differed. Historical backend versions or data differences remain possible explanations. The sample comprised one purchase of the goal's own reference product and 14 purchases of alternatives. [Fidelity protocol](fidelity-plan.md) · [Score discrepancies and input digests](fidelity.json) · [Native reward implementation](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/web_agent_site/engine/goal.py)

A separate local software check indexed the documented 1,000-product preview with the original Lucene configuration, submitted a search through Flask, followed the returned product links, selected a radio option from its original page, and submitted the simulated purchase. With an oracle title and known target, the native score was **1.00** with the requested option, **0.67** with the option omitted and **0.33** for another listed product. Only 13 eligible human goals occur in this preview. The full benchmark has 1.18 million products. Its authors report 29% success for their best model, 9.6% for their heuristic and 59% for human experts. Those benchmark rates have a different denominator and setting from this archive audit. [Native smoke result](smoke.json) · [Original benchmark and published baselines](https://webshop-pnlp.github.io/)

The authors' software is MIT-licensed. At the time of the audit the five catalog and attribute Drive IDs in the pinned installer did not deliver files anonymously. The separately linked human-session ZIP remained accessible. The catalog used for the fidelity check came from a third-party distributor. All 1,000 overlapping product and attribute records matched its two subset sizes exactly. The historical fidelity check used spaCy 3.8.11 with the `en_core_web_sm` 3.8.0 model and thefuzz 0.19.0. The code license alone does not establish redistribution or commercial resale rights for externally sourced product data. No catalog, instruction or raw session records are included here. The failed gate ended this study before any experiment grading alternative purchases. [Software license](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/LICENSE.md) · [Original download issue](https://github.com/princeton-nlp/WebShop/issues/61) · [Pinned data distributor snapshot](https://huggingface.co/datasets/YWZBrandon/webshop-data/tree/ce990fff5aee388db2706f07820c578ab68e0453)

## Reproduce

The archive audit uses Python's standard library. Run from this directory. The command fetches and verifies the official 2 MB archive under `.local/`.

```sh
python3 -m unittest -v
python3 audit.py
```

The optional native checks need the pinned upstream checkout, a working Pyserini 0.17.0 / Anserini 0.14.3 installation, Java 11 and the Python/spaCy versions above. The original project supplies an ARM Mac setup guide. Its legacy full dependency pins may require adaptation. The catalog check downloads the hashed 1,000- and 10,000-product/attribute files and reads the original human goals bundled with the checkout. Its four-file mirror cache consumes roughly 52 MB. No full-catalog download is needed. [Original ARM Mac installation notes](https://github.com/princeton-nlp/WebShop/blob/64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd/README_INSTALL_ARM-MAC.md)

```sh
git clone https://github.com/princeton-nlp/WebShop .local/upstream
git -C .local/upstream checkout 64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd
python fidelity.py --checkout .local/upstream
mkdir -p .local/upstream/data
cp .local/items_shuffle_1000.json .local/items_ins_v2_1000.json .local/upstream/data/
cp .local/upstream/baseline_models/data/items_human_ins.json .local/upstream/data/
(
  cd .local/upstream/search_engine
  mkdir -p resources resources_100 resources_1k resources_100k
  python convert_product_file_format.py
  python -m pyserini.index.lucene --collection JsonCollection --input resources --index indexes --generator DefaultLuceneDocumentGenerator --threads 1 --storePositions --storeDocvectors --storeRaw
)
python smoke_native.py --checkout .local/upstream
```
