"""Check packet integrity and recompute cross-source front alignment from saved registrations."""

import gzip
import hashlib
import itertools
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(folder, stem):
    path = folder / (stem + ".json")
    if path.exists():
        return json.load(path.open())
    return json.load(gzip.open(folder / (stem + ".json.gz")))


def yaw(d):
    x, _, z = d
    return float((np.rad2deg(np.arctan2(-z, x)) + 180) % 360 - 180)


def index(x):
    return np.floor(np.asarray(x) / 90 + 0.5).astype(int) % 4


def verify(folder, archive, prefix):
    source = read(folder, prefix + "provenance")
    record = read(folder, prefix + "manifest")
    truth = read(folder, prefix + "key")
    turns = read(folder, prefix + "front_yaw")
    reg = read(folder, prefix + "registration")
    assert len(record) == len(truth) == len(source) == len(reg)
    data = {}
    for row in record:
        key = row["id"]
        p = source[key]
        order = p["view_order"]
        assert sorted(order) == list(range(4)) and order[truth[key]] == 1
        assert p["category"] == row["category"] and p["asset"]["license"].startswith(
            "CC-BY-4.0 "
        )
        assert len(row["views"]) == len(p["sha256"]) == 4
        for expected, img in zip(p["sha256"], row["views"]):
            assert hashlib.sha256(archive.read(img)).hexdigest() == expected
        native = np.array(reg[key]["rotation"])
        assert (
            np.allclose(native @ native.T, np.eye(3)) and np.linalg.det(native) > 0.999
        )
        v = {
            "uid": p["uid"],
            "class": p["category"],
            "author": p["asset"]["author"],
            "reg": reg[key],
            "native": native,
            "texture": p["image_texture"],
        }
        if p["cano_pose"]:
            matrix = native @ np.linalg.inv(p["cano_pose"]["rotation_matrix"])
            v.update(
                frame=matrix,
                yaw=yaw(matrix[:, 2]),
                cano_class=p["cano_pose"]["category"],
            )
            assert abs((v["yaw"] - turns[key] + 180) % 360 - 180) < 1e-6
        else:
            assert key not in turns
        data[key] = v
    assert len({r["uid"] for r in data.values()}) == len(data)
    return data


def category_band(stats, category):
    ids, g = np.unique(category, return_inverse=True)
    n = len(ids)
    boot = np.random.default_rng(519).multinomial(n, np.ones(n) / n, size=5000)
    total = np.stack([np.bincount(g, weights=c) for c in stats.T], axis=1)
    means = boot @ total / (boot @ np.bincount(g))[:, None]
    delta = means[:, 1:] - means[:, 0:1]
    return {
        "objects": len(stats),
        "categories": n,
        "agreement": stats.mean(axis=0).tolist(),
        "delta_CI": np.quantile(delta, [0.025, 0.975], axis=0).T.tolist(),
    }


def calibration(rows):
    """Infer a shared convention from 0, 1, or 3 other objects in the same LVIS category."""
    by = defaultdict(list)
    for row in rows:
        by[row["class"]].append(index(row["yaw"]))
    out = []
    groups = []
    for category, bins in sorted(by.items()):
        if len(bins) < 4:
            continue
        for i, b in enumerate(bins):
            rest = bins[:i] + bins[i + 1 :]
            score = [b == 0]
            for k in [1, 3]:
                values = []
                for panel in itertools.combinations(rest, k):
                    ct = np.bincount(panel, minlength=4)
                    best = np.flatnonzero(ct == ct.max())
                    values.append((b in best) / len(best))
                score.append(np.mean(values))
            groups.append(category)
            out.append(score)
    return category_band(np.array(out), groups)


def full_rotation(n):
    """Angle to the nearest pure quarter-turn about the vertical Y axis."""
    angle = np.arange(4) * np.pi / 2
    trace = (
        n[1, 1]
        + np.cos(angle) * (n[0, 0] + n[2, 2])
        + np.sin(angle) * (n[0, 2] - n[2, 0])
    )
    return float(np.rad2deg(np.arccos(np.clip((trace.max() - 1) / 2, -1, 1))))


def summarize(data):
    all_rows = list(data.values())
    rows = [r for r in all_rows if "frame" in r]
    bins = defaultdict(list)
    for v in rows:
        bins[v["class"]].append(round(v["yaw"], 2))
    return {
        "objects": len(all_rows),
        "category_counts": dict(Counter(v["class"] for v in all_rows)),
        "textured": sum(v["texture"] for v in all_rows),
        "quarterturn_sufficient_1deg": sum(
            full_rotation(v["native"]) <= 1 for v in all_rows
        ),
        "shared": len(rows),
        "same_direction_45deg": int(sum(index(v["yaw"]) == 0 for v in rows)),
        "native_direction_agreement": int(
            sum(index(yaw(v["native"][:, 2])) == 0 for v in rows)
        ),
        "median_abs_yaw": float(np.median([abs(v["yaw"]) for v in rows])),
        "yaw_by_category": bins,
        "heldout_convention": calibration(rows),
    }


def template_agreement(query, template):
    """Transfer the label of the separate template by registering each canonical frame."""
    ref = {v["class"]: v for v in template.values()}
    vals = []
    cats = []
    for s in query.values():
        t = ref[s["class"]]
        if "frame" not in s or "frame" not in t:
            continue
        # Map the reference's OA front to its CanoVerse frame, then back to the test object's OA frame.
        axis = np.linalg.solve(t["frame"], [1, 0, 0])
        pred = s["frame"] @ axis
        vals.append(
            [
                index(s["yaw"]) == 0,
                index(s["yaw"] - t["yaw"]) == 0,
                index(yaw(pred)) == 0,
            ]
        )
        cats.append(s["class"])
    return category_band(np.array(vals, dtype=float), cats)


def run(folder):
    other = folder / "ambiguous"
    with zipfile.ZipFile(folder / "views.zip") as z:
        primary = verify(folder, z, "")
    with zipfile.ZipFile(other / "views.zip") as z:
        harder = verify(other, z, "")
        template = verify(other, z, "template_")
    category = {t["class"]: t for t in template.values()}
    assert len(category) == 15
    authors = read(other, "shares_template_creator")
    for uid, t in harder.items():
        ref = category[t["class"]]
        assert (
            hashlib.sha256(ref["uid"].encode()).hexdigest()
            < hashlib.sha256(t["uid"].encode()).hexdigest()
        )
        assert authors[uid] == (t["author"] == ref["author"])
    assert len(primary) == 122 and len(harder) == 121 and len(template) == 15
    assert not {p["class"] for p in primary.values()} & set(category)
    assert len({p["uid"] for p in (primary | harder | template).values()}) == 258
    angles = read(other, "template_key")
    choices = read(other, "templates")
    for r in read(other, "template_manifest"):
        assert choices[r["category"]] == r["views"][angles[r["id"]]]
    return {
        "primary": summarize(primary),
        "ambiguous": summarize(harder),
        "external_templates": template_agreement(harder, template),
        "shares_template_creator": sum(authors.values()),
    }


if __name__ == "__main__":
    print(json.dumps(run(ROOT), indent=2))
