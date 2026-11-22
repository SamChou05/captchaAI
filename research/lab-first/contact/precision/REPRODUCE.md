# Replay and inspect the contact precision study

Make a scratch copy of the whole parent `contact` folder, including `strong` and `precision`. It contains the frozen tracker outputs and the code used here. Use Python 3.12, NumPy 2.3.5, SciPy 1.18.1, requests and curl. Start in the parent folder. The first two downloads need only the 132 public manifests and two author-released CSVs. All calculations run offline after that. No model weights or accelerator are needed.

```sh
export PYTHONPATH=.
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python fetch.py --metadata
cd precision
python fetch_taps.py
python estimate.py --check
python select_dot.py --check
python expanded.py --check
python diagnostic.py --check
python verify.py
```

For a fully offline setup, copy the parent manifests under `contact/cache/gallery/<event>/manifest.json` and the two raw CSVs under `contact/precision/sources/`. The fetchers verify the existing files by SHA-256. The original local scratch root is `/private/tmp/lab-first/affordance/`. `CONTACT_STRONG` can point to the archived `contact/strong` directory if running from that original workspace. The [author's CSVs](https://github.com/henningpohl/hcidata/tree/fad8f707c9fbab3ea5f773dca5652d5d48f2067/data-raw) supply signed physical offsets, with units and device details explained in [the paper](https://henningpohl.net/papers/Larsen2019.pdf). The provided radial ErrorMM equals pixel radius times 25.4 divided by horizontal DPI on both phones. The projection applies the respective horizontal and vertical DPI to their own coordinate. Each event uses 20 nearest observed targets per device per user in millimeters. The neighborhood size and timing/flag sensitivities are in `results.json`. The [parent protocol](../PLAN.md) fixes the selected event IDs and [strong tracker protocol](../strong/PLAN.md) describes the RoMa v2 and AllTracker predictions.

`verify.py` checks the two raw tap files and the two frozen stronger tracker files. It checks the 27,000 trial keys and recreates full/crop performance by targeting in physical screen coordinates in an independent per-event/per-person loop. It confirms the layout can be calculated after removing all thumb and opposing-finger reference coordinates. The script checks the ideal correction, baseline and oracle hit counts. The other four checks repeat all reported metrics, including 5,000 paired bootstrap draws resampling people and source videos independently. The 132,840 matched offset applications per layout use repeated samples from the 27,000 trials. Each layout reports the actual number of distinct source taps used.

## Local examples

The image files are kept in `/private/tmp/lab-first/affordance/precision/examples/`. The wooden spoon illustrates an ideal correction, the Lego piece a disagreement between trackers and the kettle an already accurate automatic estimate. The first two columns show the same contact location at two times. The last column shows the opposing contact, RoMa estimate, ideal correction using the thumb and a sample of points after applying empirical offsets. These cases were chosen after examining the outcomes. The percent labeled “projected phone hits” integrates all 1,080 motor samples for that item. They illustrate a simulation. Recreate them from the public explorer using Pillow and Matplotlib 3.11.2.

```sh
cd ..
python fetch.py
cd precision
python examples.py /private/tmp/contact-precision-examples
```

This command renders three figures locally. The project archive contains the figure script and numeric results, with the photographs retrieved only into the local cache. [EgoContact public explorer](https://egocontact.github.io/)
