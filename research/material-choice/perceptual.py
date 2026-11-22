"""Compare material-label learning with human-trained perceptual metrics."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teachers
from analyze import FEATURES, kernels, load_study, transfer

EXPANDED = FEATURES + ("dream", "dream_dino", "dream_syn", "dino3")
CENTERED = tuple("center_" + key for key in EXPANDED)
JOINT = EXPANDED + ("center_dino", "center_resnet")
# Chosen on seeds 909–913, before repartitioning the same corpus.
FIXED = {
    "stuff": (
        "dino",
        "clip",
        "color",
        "siglip2",
        "dream",
        "dream_dino",
        "dream_syn",
        "dino3",
    ),
    "lagunas": ("resnet", "center_dino", "center_resnet"),
}


def teacher_comparison(study, features, recipe):
    counts = teachers.vote_counts(study)
    fold, panel = teachers.panel(counts)
    raw = kernels(study, "lagunas", features)
    _, triples, votes, hits = teachers.collect(
        raw, fold, counts, panel, names=features, recipe=recipe
    )
    return {
        "comparisons": len(triples),
        "votes": int(votes.sum()),
        "frozen_recipe": "+".join(recipe),
        "agreement_pct": teachers.metric(votes, hits),
        "four_humans_minus": {
            key: teachers.difference(triples, votes, hits["four_humans"] - hits[key])
            for key in ("model_soft", "model_hard", "frozen")
        },
    }


def main():
    study = load_study(__doc__)
    if "stuff_dream" not in study:
        sys.exit(
            "Run prepare_perceptual.py on this directory to add the perceptual kernels."
        )
    output = {}
    for name in ("stuff", "lagunas"):
        reports = {
            "original": transfer(study, name),
            "dream_only": transfer(study, name, ("dream",)),
            "expanded": transfer(study, name, EXPANDED),
            "centered": transfer(study, name, CENTERED),
        }
        if name == "lagunas":
            reports["joint"] = transfer(study, name, JOINT)
        features = JOINT if name == "lagunas" else EXPANDED
        reports["fixed_recipe"] = transfer(
            study, name, features, seeds=range(2201, 2206), recipe=FIXED[name]
        )
        output[name] = reports
    output["teachers"] = {
        "original": teacher_comparison(study, FEATURES, teachers.FROZEN),
        "expanded": teacher_comparison(study, EXPANDED, teachers.FROZEN),
        "joint": teacher_comparison(study, JOINT, FIXED["lagunas"]),
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
