# Tap the subject to cut it out

**The point inside the object carries information after the object has been identified.** A segmentation model uses that precise point to generate a mask. RClicks researchers trained a model of where people tend to click, then used it to benchmark segmentation systems. In the paper’s first-click results the learned simulator picked the same best model as real users on all five benchmarks. A geometric center picked the best on four. The initial click collection had demonstrable value. The strongest case for additional taps would be a new image or interaction where the trained simulator makes systematically different choices from people. [Paper](https://arxiv.org/html/2410.11722v1) · [Original task and code](https://emb-ai.github.io/rclicks/)

## What participants saw

The researchers showed a photo for 1.5 seconds, the isolated target in its original position against gray for two seconds, and the photo again for 1.5 seconds before a click was possible. The study separately tested a 2.5-second text description on 100 images. Asking “Tap the dog to cut it out” immediately on the original image would shorten and change this procedure. The original team filtered batches by in-mask accuracy and discarded outlying taps. The released records identify desktop or mobile, object, coordinates and image dimensions. They omit listener IDs, response times and raw rejected trials. The paper says participants saw any image at most once and different participants were used for each display mode. The record supports estimating the distribution of accepted clicks. First-attempt accuracy, speed and skips for a simultaneous prompt require a new study. [Protocol, §§3.2–3.3](https://arxiv.org/html/2410.11722v1#S3)

The first-click release contains 185,349 retained records on 3,824 object entries, plus subsequent corrective clicks. An object’s outline is the coarse acceptance key. The original preview showed that very outline at its true position, and the click simulators are explicitly given the mask for benchmarking. Their scores below measure how closely simulated clicks predict real editing performance. Verification against a model seeing only the visitor’s inputs is a separate question.

## Does real interaction change which editor a lab picks?

We extracted all 33 configurations × five datasets from Table 12. For each simulator we identified the configuration with the highest predicted mean first-click IoU, then looked up its actual mean when prompted by real clicks. IoU measures the fraction of the union of the proposed cutout and target that the two masks share. All values below are percentages. [Source table](https://arxiv.org/html/2410.11722v1#A3) · [Data](published.csv) · [Reproduction](published.py)

| Benchmark | Best using real taps | Score of the model picked by the center | Score of the model picked by learned clicks |
| --- | --- | ---: | ---: |
| GrabCut | AdaptClick, 90.31 | 90.31 | 90.31 |
| Berkeley | CFR-ICL, 85.05 | 83.73 | 85.05 |
| DAVIS | AdaptClick, 76.57 | 76.57 | 76.57 |
| COCO-MVal | CFR-ICL, 81.18 | 81.18 | 81.18 |
| TETRIS | CFR-ICL, 85.92 | 85.92 | 85.92 |

Across all 165 reported means, the average absolute prediction error was **1.87 IoU points** using the center and **0.57** using learned clicks. If the lab chooses between two configurations selected uniformly from the 33, mean loss relative to the better real-tap result was **0.103 points** with center and **0.0064** with learned clicks. These descriptive comparisons use the published rounded means, equally weight the datasets and treat ties as random choices. The two repeated SAM 2.1 labels retain distinct row indices. The learned simulator was trained using TETRIS clicks. The cohorts have overlap, including 17 photos shared between GrabCut and Berkeley. The five rankings cover this collection of configurations and datasets.

## Does a new device or cue warrant fresh taps?

We replayed two changes on the same objects. One uses desktop users to predict mobile touches. The other uses people shown the cutout to predict people given a text description. We tested whether adding a tap under the new condition improves the forecast of a different person’s tap under that condition. Our metric is the energy score, a proper scoring rule for a spatial distribution, expressed in percent of the image diagonal. Lower is better. This measures how closely a simulated distribution resembles human inputs. [Script](shifts.py) · [Data](https://github.com/emb-ai/rclicks/tree/e20bf7636198545331a9d383b77e42107e97ea09/datasets)

| Prior observations on the same object | Prior error | After one tap under new conditions | Error reduction |
| --- | ---: | ---: | ---: |
| Desktop, median 25 taps → mobile | 3.865 | 3.822 | 1.11% |
| Cutout preview, median 47.5 taps per device → text preview | 5.013 | 5.000 | 0.26% |

In the mobile replay with just three desktop clicks in hand, the next mobile click reduced error by 0.120 units [0.110, 0.130] more than a fourth desktop click. For the cue change, a first text-cued tap beat a fourth cutout-cued tap by 0.053 units [0.030, 0.081]. The extra observation matters more early in collection. Improved prediction of click positions needs a downstream test to establish improved cutouts.

The mobile replay includes all 3,824 object entries. The text replay includes 100 images × two devices with 19,185 retained first clicks across the two cues. We fitted the weight of new-condition clicks in a mixture with archived old-condition clicks by five-fold cross-fitting on other image IDs. For each object we integrated over all ways of sampling k new clicks and an additional held-out response without replacement. Intervals resample reported dataset/image IDs as clusters 2,000 times, conditional on the fitted weights. Corresponding images across datasets may share pixels. The energy-score identity matched explicit enumeration over toy samples, and a second pass reproduced the scores exactly. The cue experiment assessed the original timed text preview. [Collection and analysis](https://arxiv.org/html/2410.11722v1#S3.SS2)

Use NumPy and SciPy. Run `python3 -B published.py` and `python3 -B shifts.py /path/to/rclicks/datasets`. The pinned upstream revision is `e20bf7636198545331a9d383b77e42107e97ea09`. The SHA-256 of `clicks.csv` is `5ce02e05f7f5517501a0a70e2cc64b77f7c5a0a3b13e34570bbb33406c8be3af` and of `previews.csv` is `abda232f0c9065bf51b3da8956d0e08150d33507d7732a00edd9232b3a78e62d`.

## Can taps train an editor to pick a better mask?

From this directory, use the prepared arrays described in [SAM preparation](sam/README.md). To replay each comparison run

```sh
data=/private/tmp/lab-first/rclicks/sam
python3 -B train.py "$data/base.npz" "$data/learned.npz"
python3 -B train.py "$data/base.npz" "$data/learned.npz" "$data/DAVIS_test.npz" --sequences sam/davis_sequences.csv
python3 -B audit.py "$data" apple/points.csv.gz
```

We reproduced the published SAM 2.1 Tiny single-mask scores on GrabCut and Berkeley to both decimals. We replayed all 7,254 actual first taps across 150 annotated objects on 129 distinct photos. For each tap, SAM also provides three alternative masks. We trained a small selector among the three using candidate features available from the image, click and SAM output. The reference masks provide the IoU supervision. The only difference across training arms is the location of the prompt on each of 64 training photos. We compare one human tap, one distance-transform center or one point sampled uniformly inside the object. We evaluate the selected mask when real people click on held-out photos. This tests the value of real tap coordinates conditional on the lab already having accurate training masks. [Training script](train.py) · [SAM preparation](sam/)

The default single mask achieved **74.93% mean IoU**. Selecting from the three masks after training on one tap per photo yielded **84.91%** with actual taps, **84.84%** with one tap from the original trained simulator, **83.97%** with uniform points and **85.50%** with center points. Human minus learned was **+0.07 points [−0.19, +0.30]**, and human minus center was **−0.60 points [−1.59, +0.22]**. Using three human taps for each training photo gave **84.83%**. The rate of poor cutouts (IoU <0.5) was 10.84% with human training and 9.79% with center training. The team’s simulator reproduced each of the 150 published per-object NSS and PDE scores with a maximum relative difference of 0.046%. [Simulator checks](simulator/README.md)

**External test on DAVIS.** We froze the protocol, trained on 64 distinct GrabCut/Berkeley photos per draw and evaluated on 16,975 actual first clicks across 345 frames from 50 independent video sequences. Mean IoU was **79.81% with human training and 79.80% with matched simulator training**. The difference was +0.008 points [−0.036, +0.047]. Selecting the largest of the three candidate masks gave 79.83%, and the oracle achieved 80.51%. Scores average within frame, then within sequence, then across the 50 videos. Intervals resample videos. Real training offered little headroom over a simple policy in this domain. All frames and masks were independently matched to the original DAVIS videos. [Frame mapping and mask validation](sam/README.md)

**Auditing one photo.** We also tested how much an observation on the exact item adds when a lab has a reference outline and can replay 128 simulated clicks. Across the same 129 distinct photos, adding one real click reduced Brier error for predicting whether the next person’s first SAM mask has IoU below 0.5 from 0.09033 to 0.08954. Three clicks reduced it to 0.08827. For a direct decision between the default SAM output and the instance selected by the tap in Apple Vision, choosing per object using 128 simulated points gave 92.480% IoU against a held-out real tap. Incorporating a real click raised this to 92.490%, a gain of **+0.010 points [−0.007, +0.036]**. This is a benchmark diagnostic with the reference outline available. On other source images we fit the weight on human vs simulated outcomes by minimizing expected squared error. We averaged over every assignment of one or three clicks to the initial sample and a distinct person to evaluation. The risk formula matched exhaustive toy permutations. [Audit](audit.py) · [Apple Vision output and controls](apple/README.md)

We use five folds by SHA-256 of RGB pixels, so that repeated photos remain in one fold. We fit on 64 distinct source photos at a time, sampling one annotated object per photo and the indicated number of prompts for that object. A ridge model fits each mask’s IoU relative to the three-mask mean, with training-only RMS scaling and regularization 0.1 on the mean squared error. The same training photos are used for each arm across 40 repetitions. We score held-out human taps, averaging first across taps of an object, then objects in a photo, then equally across photos. Intervals resample whole photos 4,000 times conditional on fitted models. Rater IDs are absent, so the split establishes independent photos, with rater overlap unresolved. Run `python3 -B train.py /private/tmp/lab-first/rclicks/sam/base.npz` for these results.
