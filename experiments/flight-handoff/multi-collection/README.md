# Flight collection replication

This runner collects three matched pairs of flight demonstration datasets in the original simulated Alaska Airlines interface. It trains 18 adapters and scores the ability of each student to complete a fresh itinerary from a blank form. The earlier six fixed adapters and the untrained base provide controls. The frozen sampling and analysis decisions are in the [protocol](design.md).

The manifest excludes 306 distinct earlier requests. All 144 proposed training requests were new. Four duplicate proposals were skipped to obtain 1,325 unique evaluation requests, of which the first 375 form the common panel for all 25 policies. The [locked manifest](design.lock.json) has SHA-256 `768345cf710bddbd928675d8fad028476549bfd4599e21a5672af4197ef8eb01`.

## Running locally

Install the browser, pinned WGE tree, ten public reference recordings, MLX environment and both model snapshots using the [flight study setup](../README.md). The original adapters must be present under `../.local/model-study/main-da6b7d422e97`, relative to this directory. Set `FLIGHT_ARCHIVED_STUDY` to the absolute path of an alternate copy of that same run if needed. The runner checks the six saved fits against their published metadata and frozen adapter file hashes. Model collection, training and evaluation use local hardware.

Run these commands from this directory.

```sh
node --test *.test.cjs
python3 -m unittest -v test_analyze.py
node run.cjs --lock
node run.cjs --run
```

`--lock` opens fresh native browser forms, reads their generated trip instructions and closes them. It verifies an existing manifest byte for byte. `--run` verifies the manifest’s input hashes and saves progress under `../.local/multi-collection-<digest>/`. It reuses saved teacher traces and replay audits, completed adapter fits and completed student evaluation packets. Use one runner at a time per study directory. Keep other GPU jobs off the machine during execution because the native task has a wall-clock deadline.

Budget roughly two to four hours and one to two GB of additional working storage on the original Apple Silicon host with both snapshots cached. This estimate scales the earlier local collection, fitting and evaluation times to 288 teacher attempts, 288 browser replays, 18 fits and 16,025 student episodes. Actual time depends on handoff yields, the number of actions the models take and local load.

The completed export in `../results/qwen-flight-multi-collection/` contains `scores.jsonl.gz` with one numeric outcome per policy and trip, and `summary.json` with denominators, paired effects, uncertainty, costs and file hashes. To regenerate the export from a completed run, use `python3 analyze.py RUN_DIRECTORY OUTPUT_DIRECTORY`.

Run `python3 verify.py` to independently recompute the published rates, paired counts, bootstrap intervals and archived noninferiority tests from the score export. Add `--run-directory RUN_DIRECTORY` to audit all browser traces, replay checks, retained training labels and adapter hashes against that export.

The [results report](../results/qwen-flight-multi-collection/README.md) includes individual fits and collection costs. Run `python3 plot.py` with Matplotlib installed to redraw its figure from the published numerical summary.

The protocol measures whether independently prompted two-action contributors produce competitive demonstrations on one fixed interface. The initial card and current form stay visible to each contributor. Both students later work alone and receive their complete action history. No human time or website conversion is measured in this experiment.
