"""Recreate or check all archived trajectories using the published HANDLOOM weights.

First run source.py. See README for the heavier upstream inference dependencies.
"""

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import source
from common import ARCHIVE, RECORDS, center_stroke, read_source, seed, waypoints
from route import candidates, stroke_from_click


def model(folder):
    # The original tracer hardcodes CUDA and a relative checkpoint path,
    # so adapt these statements in memory. Its checkpoint supplies all weights.
    sys.path.insert(0, str(folder))
    filename = folder / "handloom_pipeline/tracer.py"
    checkpoint = folder / source.CHECKPOINT
    text = filename.read_text()
    text = text.replace(".cuda()", ".cpu()")
    text = text.replace("pretrained=self.trace_config.pretrained", "pretrained=False")
    text = text.replace(
        "torch.load('../models/tracer/tracer_model.pth')",
        f"torch.load({str(checkpoint)!r},map_location='cpu',weights_only=True)",
    )
    module = {"__name__": "handloom_cpu"}
    exec(compile(text, str(filename), "exec"), module)  # noqa: S102 - source.verify checks the pinned module
    tracer = module["Tracer"]()
    tracer.trace_model.eval()
    return tracer


def predict(tracer, image, truth, click):
    image = (image / 255).astype(np.float32)

    def trace(stub):
        # HANDLOOM takes y,x seeds and returns y,x. All analysis uses x,y.
        initial = np.rint(stub).astype(int)[:, ::-1]
        result, _ = tracer._trace(
            image, initial, exact_path_len=160, model=tracer.trace_model
        )
        return np.array(result)[:, ::-1]

    paths = {"fwd": trace(seed(truth)), "back": trace(seed(truth[::-1]))}
    if click is not None:
        options = candidates(paths["fwd"], paths["back"])
        reference = center_stroke(truth)
        for name, stub in {
            "pseudo": center_stroke(options[0]["path"]),
            "waypoint": stroke_from_click(options, reference[1]),
            "codex": stroke_from_click(options, click),
            "mid": reference,
        }.items():
            paths[name + "_fwd"] = trace(stub)
            paths[name + "_back"] = trace(stub[::-1])
    return {k: v.tolist() for k, v in paths.items()}


def records(folder, ids=range(110)):
    split = source.splits(source.verify(folder))
    guesses = waypoints()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    os.environ["MPLBACKEND"] = "Agg"
    tracer = model(folder)
    with torch.inference_mode():
        for k in ids:
            photo, seen = split[k]
            image, truth = read_source(folder, k)
            click = None if seen else guesses[k][1]
            paths = predict(tracer, image, truth, click)
            yield {
                "record": k,
                "photo": photo,
                "seen_in_train": seen,
                "truth": truth.tolist(),
                "paths": paths,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--write", action="store_true", help="regenerate traces.jsonl.gz"
    )
    args = parser.parse_args()
    lines = []
    for r in records(args.folder.resolve()):
        k = r["record"]
        if not args.write and RECORDS.get(k) != r:
            raise ValueError(f"Regeneration changed record {k}")
        lines.append(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")
        if len(lines) % 10 == 0:
            print(f"Processed {len(lines)}/110", flush=True)
    if args.write:
        ARCHIVE.write_bytes(gzip.compress("".join(lines).encode(), mtime=0))
    print(f"{'Wrote' if args.write else 'Verified'} {len(lines)} records.")


if __name__ == "__main__":
    main()
