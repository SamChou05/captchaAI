"""Apply the frozen protocol to the Russian layout from FUTO's cross-script test."""

import json
from pathlib import Path

import numpy as np
from executorch.runtime import Runtime

import prepare
import synth
from calibrate import reference
from calibrate import run as calibrate_layout
from encode import encode


def prepare_source(layout):
    grid = "extra" if layout == "russian_extra" else "default"
    config = json.loads(Path("gridname_to_grid.json").read_text())[grid]
    keys = {
        k["label"]: k["hitbox"] for k in config["keys"] if k.get("label", "").isalpha()
    }
    x0, y0, w, h = 0, 0, config["width"], config["height"]
    if layout != "russian_full":
        y0 = min(v["y"] for v in keys.values())
        h = max(v["y"] + v["h"] for v in keys.values()) - y0
    out = [
        {
            "letter": letter,
            "cx": (v["x"] + v["w"] / 2 - x0) / w,
            "cy": (v["y"] + v["h"] / 2 - y0) / h,
        }
        for letter, v in keys.items()
    ]
    (prepare.ROOT / "layouts" / f"{layout}.json").write_text(json.dumps({"keys": out}))
    prepare.PAIRS[layout] = "ru"
    stored = []
    xy = []
    for i, line in enumerate(Path("valid.jsonl").read_text().splitlines()):
        r = json.loads(line)
        c = r["curve"]
        if c["grid_name"] != grid:
            continue
        word = prepare.normalize(r["word"], keys)
        if not 3 <= len(word) <= 16:
            continue
        points = [
            {"x": (x - x0) / w, "y": (y - y0) / h, "t": t}
            for x, y, t in zip(c["x"], c["y"], c["t"])
        ]
        val = prepare.resample(points)
        if val is None:
            continue
        trace, ms = val
        held = prepare.bucket("word:" + word) % 2 == 0
        # Group by word only. The public set omits person and session IDs.
        stored.append(
            {
                "id": i,
                "word": word,
                "session": None,
                "test_word": held,
                "test_user": held,
                "ms": ms,
                "first": False,
            }
        )
        xy.append(trace)
    np.savez_compressed(
        synth.OUT / f"{layout}_data.npz", xy=np.stack(xy), items=json.dumps(stored)
    )


if __name__ == "__main__":
    guides = synth.english_pool()
    program = Runtime.get().load_program("weights/honorable_sturgeon/model_fp32.pte")
    net = program.load_method("forward")
    ref = reference()
    import sys

    for layout in sys.argv[1:] or ("russian", "russian_full", "russian_extra"):
        prepare_source(layout)
        synth.prepare(layout, *guides)
        encode(layout, net)
        train = "russian" if layout == "russian_extra" else layout
        calibrate_layout(layout, ref, train)
