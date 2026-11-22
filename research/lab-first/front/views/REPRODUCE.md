# Reproducing the viewpoint comparison

## CPU replay

Run in a fresh scratch directory from this archive. The source files on Hugging Face total 8.18 GB. `fetch.py meta` uses HTTP byte ranges to retrieve approximately 10 MB of table metadata and non-image columns. It keeps rows for the specified household categories. The archived compressed files contain newly computed model scores and source triplet IDs. The original rankings, response times and geometric features come from the authors at replay time. [Pinned release, Apache 2.0](https://huggingface.co/datasets/kopetri/human_viewpoint_preferences/tree/8c61d49b5383552ba6992df6d7da54f3465a7f4c) · [Underlying ModelNet](https://modelnet.cs.princeton.edu/)

```bash
work=$(mktemp -d)
mkdir "$work/replication"
cp ./*.py ./*.json scores.jsonl.gz "$work/"
cp replication/scores.jsonl.gz "$work/replication/"
cd "$work"
python3.12 -m venv env
source env/bin/activate
pip install numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 pyarrow==26.0.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$work"
python fetch.py meta
python prepare.py
python analyze.py --known > within-replay.json
python category.py > discovery-replay.json
python category.py --replication > followup-replay.json
diff -u within.json within-replay.json
diff -u discovery.json discovery-replay.json
diff -u followup.json followup-replay.json
```

## Protocol

1. Reconstruct the original three-way choices using mesh ID and consecutive camera indices in groups of three. Order the cameras by index within each menu. Keep menus with two nonfailed responses and verify each respondent assigned the three distinct ranks. Include all disagreements. This follows the authors’ matching of participant slots within a triplet. The release omits persistent participant IDs. Holdouts are by mesh ID, with possible repeated participants across menus and possible similar designs across meshes. [Author parser](https://github.com/kopetri/human_viewpoint_metric/blob/be0261a352b84dd7fd9d9c03400f237455fea141/learning/dataset.py)
2. The initial types are bed, bookshelf, chair, desk, dresser, lamp, night stand, sofa, table and TV stand. In the released training, validation and test partitions these give **5,476 / 316 / 900** eligible triplets from **920 / 60 / 170** meshes. These are 92 / 6 / 17 meshes per type (the paper describes 93 / 5 / 17). The follow-up uses **291 / 811** validation/test menus for nine additional categories, with **6 / 17** meshes of each type. See the [fixed follow-up protocol](PLAN.md). Each candidate set consists of three perspective renders of a single mesh. These are the actual images associated with the human rankings.
3. The authors’ filtered and unfiltered CNNs compare two images. For each possible pair, run both orders, symmetrize win probabilities, and use mean win probability against the other two candidates as each view’s score. Also run their released single-image score network. For Qwen3.5-9B, permute the three original 256 × 256 images using SHA-256 of the menu key and concatenate them horizontally. Ask which view seems most familiar for quick recognition. Take the next-token log probabilities for A/B/C and restore source camera order. The second prompt available on the initial categories names the product type and rotates positions by one. Model inputs exclude labels and camera parameters. [Model files](https://huggingface.co/datasets/kopetri/human_viewpoint_preferences/tree/8c61d49b5383552ba6992df6d7da54f3465a7f4c) · [VLM prompts](vlm.py)
4. Train a histogram gradient boosting regressor on each training view’s fraction of best votes. Use category, projected area, silhouette length, above-view preference, surface visibility, entropy, KL divergence, maximum depth, camera XYZ, absolute XYZ, and deviations from the menu mean. The authors’ mutual-information column is absent on training/validation rows. Use 150 iterations, 15 leaves, learning rate .08, L2 = 2. This is a **human-trained** geometry comparator. The equal-family consensus averages standardized scores across geometry, the CNN family and the VLM family. The learned stack uses conditional logit, centering features within each menu and scaling on development menus. Optimization minimizes summed cross-entropy plus squared coefficient norm. The optional full-ranking loss adds the conditional probability of preferring the runner-up to the worst view.
5. In `within.json`, first compare pre-existing selectors. For a same-menu comparison, train a stack on both directions of each validation pair. At test time, supply one reviewer’s best choice (or best and worst) as extra indicators and predict the **other** reviewer’s choice, then swap their roles. For sparse calibration on earlier meshes sample 32, 128 or 316 validation triplets without replacement and one actual voter per triplet, averaging 20 draws. Compare with labels from the VLM or consensus on the same training menus. For additional labels *after validation calibration*, start with all 632 validation votes, obtain 128 or 512 votes from four of five mesh folds of the test partition, then score the fifth fold. Repeat across folds and 10 draws. This tests updating the stack of scorers.
6. In `discovery.json`, withhold each furniture type from geometry training and stack calibration in turn. Fit an additive geometry correction for that type from 8 or 24 best choices on its six validation meshes. The old stack supplies fixed logit offsets. The correction uses seven geometric descriptors and signed and absolute XYZ, standardized on the old validation set, clipped to ±4 SD, with penalty 4 times squared coefficient norm. Evaluate on 17 new meshes per type. Repeat when the old geometry model has seen that type. The post hoc mature-control analysis trains geometry on the historical training menus from all 19 types and learns the direct-vote combination on all 607 validation menus. This analysis was added after inspecting the follow-up. The frozen author CNNs have seen other meshes of all types in training. `followup.json` fixes the same method and uses the ten furniture types as the old catalog. Controls use labels from the prior, consensus, Qwen, or the unfiltered CNN. The score with explicit pose removed only changes the local correction. The second VLM prompt was supplementary to the first furniture result. The type transfer comparison uses the original prompt as planned. Run `python category.py --known` for the two-prompt discovery sensitivity, and `python analyze.py` for the original one-prompt calibration and direct comparison.
7. A decision succeeds when the chosen image matches a test participant’s best view. Report the probability that the chosen view was their worst separately. Each menu has two rankings. For randomized training, average the outcomes of separate fits, giving each menu equal weight. Report paired 95% percentile intervals from 5,000 resamples of whole test meshes (seed 91). These intervals condition on the development objects, types, fitted models, sampled labels and recorded participants. Variation across new annotators or new catalogs may be larger. A supplementary category bootstrap uses only 9 or 10 units. The code uses the authors’ original partitions and verifies disjoint mesh IDs. The study reports participant independence within a menu. Pretraining overlap for Qwen and exact training histories of the released checkpoints remain uncertain.

## Optional local image inference

The image fetch downloads compressed RGB chunks from the pinned Parquet files and retains only the selected renders. The 3D files, masks and depth fields are unnecessary. Source photos, models, labels and checkpoint weights stay external to this archive. Run the following in the scratch directory above with Apple silicon. CNN inference uses CPU and the 4-bit VLM uses MLX. The original Qwen checkpoint was already cached locally. The three CNN checkpoints together are about 5 MB. [CNN architecture](https://github.com/kopetri/human_viewpoint_metric/blob/be0261a352b84dd7fd9d9c03400f237455fea141/learning/network.py) · [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [Pinned MLX weights](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit/tree/938d8919941c6e7efd3c7150eff7fe9d12afa631)

```bash
pip install torch==2.15.0 pillow==13.0.0 mlx-vlm==0.7.12 mlx==0.32.4 transformers==5.23.0
python fetch.py images
modelbase=https://huggingface.co/datasets/kopetri/human_viewpoint_preferences/resolve/8c61d49b5383552ba6992df6d7da54f3465a7f4c
curl -fsSL "$modelbase/filtered.ckpt" -o filtered.ckpt
curl -fsSL "$modelbase/unfiltered.ckpt" -o unfiltered.ckpt
curl -fsSL "$modelbase/score_model.ckpt" -o score.ckpt
curl -fsSL https://raw.githubusercontent.com/kopetri/human_viewpoint_metric/be0261a352b84dd7fd9d9c03400f237455fea141/learning/network.py -o network.py
hf download mlx-community/Qwen3.5-9B-MLX-4bit --revision 938d8919941c6e7efd3c7150eff7fe9d12afa631 --local-dir qwen
export HF_HUB_OFFLINE=1
python cnn.py
python vlm.py ./qwen
python vlm.py ./qwen --known
python analyze.py --merge
(
  cd replication
  python ../cnn.py
  python ../vlm.py ../qwen
  python ../analyze.py --merge
)
```

The VLM resumes by menu ID within the same directory. Use a fresh scratch directory for different models or prompts. Merge replaces the local copy of the compressed scores. Rerun the three CPU analyses above to compare the resulting measurements. Floating-point outputs may differ on other systems.
