"""Write a compact aggregate report with the data and packet checks."""

import json
from collections import Counter
from pathlib import Path

from prepare import MODELS, MOTIONS, ORIGINAL_DIGEST, REVISION, sha

from prior import ROOT


def read(name):
    return json.loads((ROOT / name).read_text())


def main():
    pairs = read("pairs.json")
    manifest = read("../manifest.json")
    prov = read("../provenance.json")
    ids = {r["id"] for r in manifest}
    scene_ids = {r["scene"] for r in prov}
    combos = {(r["model"], r["action"], r["scene"]) for r in prov}
    assert (
        len(ids)
        == len(manifest)
        == len(prov)
        == len(combos)
        == len(MODELS) * len(MOTIONS) * len(scene_ids)
        == 208
    )
    for rec, source in zip(manifest, prov, strict=True):
        assert set(rec) == {"id", "path", "action", "scene", "kind"}
        assert all(rec[k] == source[k] for k in rec)
        assert sha(Path(rec["path"])) == source["sha256"]
    pilot_pairs = [p for p in pairs if p["id1"] in ids and p["id2"] in ids]
    counts = {
        "revision": REVISION,
        "source_digest": ORIGINAL_DIGEST,
        "scenes": len({p["scene"] for p in pairs}),
        "models": len({p["model1"] for p in pairs} | {p["model2"] for p in pairs}),
        "commands": len(MOTIONS),
        "clips": len(read("clips.json")),
        "pairs": len(pairs),
        "votes": sum(len(p["votes"]) for p in pairs),
        "ties": sum(2 * p["votes"].count("A") == len(p["votes"]) for p in pairs),
        "sizes": dict(Counter(len(p["votes"]) for p in pairs)),
        "pilot_clips": len(manifest),
        "pilot_scenes": len(scene_ids),
        "pilot_matched_pairs": len(pilot_pairs),
        "pilot_matched_votes": sum(len(p["votes"]) for p in pilot_pairs),
    }
    panel = read("panel.json")
    output = {
        "data": counts,
        "prior_candidates": panel.pop("prior_candidates"),
        "routing": read("routing.json"),
        "automatic": read("automatic.json"),
        "panels": {},
    }
    for key, rec in panel.items():
        output["panels"][key] = {
            s: r
            for s, r in rec["subsets"].items()
            if s == "all"
            or (
                s in ("near_even", "near_even_generators")
                and key in ("random_vote_3", "random_vote_5", "later_batch_5")
            )
        }

    # Round output numbers for cross-platform numerical comparisons.
    def tidy(x):
        if isinstance(x, float):
            return round(x, 6)
        if isinstance(x, dict):
            return {k: tidy(v) for k, v in x.items()}
        if isinstance(x, list):
            return [tidy(v) for v in x]
        return x

    Path("results.json").write_text(
        json.dumps(tidy(output), indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
