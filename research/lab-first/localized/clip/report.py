"""Re-score chosen inspection points on exact held-out human boxes."""

from pathlib import Path
import json, sys
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def metrics(box, pt):
    # One point per image. The crop shifts inward at boundaries, keeping its area fixed.
    hit = ((pt >= box[:, :2]) & (pt <= box[:, 2:])).all(-1).astype(float)
    left = (pt - 0.125).clip(0, 0.75)
    right = left + 0.25
    inter = np.maximum(
        0, np.minimum(right, box[:, 2:]) - np.maximum(left, box[:, :2])
    ).prod(axis=-1)
    area = (box[:, 2:] - box[:, :2]).prod(axis=1)
    return dict(hit=hit, iou=inter / (area + 0.0625 - inter))


def summarize(vals, group):
    # Every clip equally weighted; seeds averaged first; resample whole raters.
    _, index = np.unique(group, return_inverse=True)
    n = np.bincount(index)
    sample = np.random.default_rng(271).integers(len(n), size=(2000, len(n)))

    def compare(a, b):
        diff = a.mean(axis=0) - b.mean(axis=0)
        sums = np.bincount(index, weights=diff)
        boots = sums[sample].sum(1) / n[sample].sum(1)
        return dict(delta=diff.mean(), ci=list(np.quantile(boots, [0.025, 0.975])))

    diff = {}
    for count in [32, 256]:
        ref = f"human_center_{count}"
        controls = [
            "center",
            "qwen_direct",
            "doctor_direct",
            "mixture_direct",
            *[
                f"{name}_{count}"
                for name in (
                    "human_uniform",
                    "human_box",
                    "shuffled",
                    "qwen",
                    "doctor",
                    "doctor_map",
                    "mixture",
                    "fixed",
                )
            ],
        ]
        diff[str(count)] = {
            name: compare(vals[ref], vals[name]) for name in controls if name in vals
        }
    diff["acquisition"] = {}
    for name in ("add_random32_256", "add_disagreement32_256"):
        if name in vals:
            diff["acquisition"][name] = compare(vals[name], vals["mixture_256"])
    return dict(
        n=len(group),
        workers=len(n),
        mean={k: float(s.mean()) for k, s in vals.items()},
        contrasts=diff,
    )


def score():
    rows = [
        r
        for r in map(json.loads, open(ROOT / ".work/items.jsonl"))
        if r["split"] != "train"
    ]
    assert len(rows) == 256
    boxes = np.array([r["box"] for r in rows])
    predictions = np.load(OUT / "locations.npz")
    values = {}
    for k, v in predictions.items():
        assert (
            v.shape[1:] == (256, 2)
            and np.isfinite(v).all()
            and v.min() >= 0
            and v.max() <= 1
        )
        for metric, s in metrics(boxes, v).items():
            values[k + "__" + metric] = s
    doc = {
        r["id"]: r["point"]
        for r in map(json.loads, open(ROOT / "data/imagedoctor.jsonl"))
    }
    dpt = np.array([doc.get(r["id"]) or [0.5, 0.5] for r in rows])[None]
    for metric, s in metrics(boxes, dpt).items():
        s[:, [r["id"] not in doc for r in rows]] = np.nan
        values["doctor_direct__" + metric] = s
    np.savez_compressed(OUT / "outcomes.npz", **values)


def main():
    if "--score" in sys.argv:
        score()
    rows = [
        r
        for r in map(json.loads, open(ROOT / "data/manifest.jsonl"))
        if r["split"] != "train"
    ]
    workers = np.array([r["worker"] for r in rows])
    small = np.array([r["small"] for r in rows])
    visual = np.array([r["visual"] for r in rows])
    doc = {r["id"] for r in map(json.loads, open(ROOT / "data/imagedoctor.jsonl"))}
    matched = np.array([r["id"] in doc for r in rows])
    vals = np.load(OUT / "outcomes.npz")
    values = {}
    for key in vals.files:
        name, metric = key.split("__")
        values.setdefault(name, {})[metric] = vals[key]
    result = {}
    for name in ["same", "transfer"]:
        subset = np.array([r["split"] == name for r in rows])
        for size, mask in [
            ("all", subset),
            ("small", subset & small),
            ("visual", subset & visual),
            ("specialist", subset & matched),
        ]:
            if not mask.any():
                continue
            result[f"{name}_{size}"] = {
                score: summarize(
                    {
                        k: v[score][:, mask]
                        for k, v in values.items()
                        if k != "doctor_direct" or size == "specialist"
                    },
                    workers[mask],
                )
                for score in ["hit", "iou"]
            }
            print(
                name,
                size,
                {
                    k: round(v, 3)
                    for k, v in result[f"{name}_{size}"]["hit"]["mean"].items()
                },
            )
    (OUT / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
