"""Create the compact archive report, omitting item- and participant-level data."""

import json
from pathlib import Path


def read(name):
    return json.loads(Path("results", name + ".json").read_text())


def small(stats):
    return {
        name: {
            k: round(z, 7)
            for k, z in [
                ("value", v["estimate"]),
                ("gain", v["gain"][0]),
                ("low", v["gain"][1]),
                ("high", v["gain"][2]),
            ]
        }
        for name, v in stats["models"].items()
        if name in ("auto", "uniform", "plus1", "plus3", "favorite1", "favorite3")
    }


def main():
    result = {}
    for pool in ["calibration", "tan"]:
        m = read(pool)
        result[pool] = dict(summary=m["description"], pairs=m["total_pairs"])
        for key in ("", "direct_", "strong_"):
            d = read(key + pool)
            result[pool][key.strip("_") or "primary"] = {
                k: small(v)
                for k, v in d["results"].items()
                if k
                in [
                    "all/pairs",
                    "all/best_two",
                    "best_all",
                    "all/brier",
                    "within_person/pairs",
                    "first_target/pairs",
                    "first_trial/pairs",
                    "first_probe/pairs",
                    "short/pairs",
                ]
            }
    result["outside"] = {
        p: {"counts": v["counts"], "pairs": small(v["results"]["all/pairs"])}
        for p, v in read("outside").items()
    }
    result["four"] = read("four")
    result["four_model"] = read("four_model")
    result["foils"] = read("foils")
    result["timed"] = small(read("timed")["results"]["all/pairs"])
    Path("summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
