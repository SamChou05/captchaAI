"""Per-person proxy labels for one automatically suggested edit or a group."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from inputs import CC, ROOT, allow, index

NAMES = ["any", "both", "pair"]


def judgments():
    records = json.loads(Path("automatic.json").read_text())
    answers = np.loadtxt("automatic/answers.csv", delimiter=",", dtype=int)
    assert len(records) == len(answers) == 336 and answers.shape[1] == 6
    assert np.array_equal(answers[:, 0], np.arange(1, 337))
    assert np.all((answers[:, 1:] >= 0) & (answers[:, 1:] <= 100))
    assert np.all(np.diff(answers[:, 3:], axis=-1) <= 0)
    qr = {
        v["id"]: v
        for v in map(json.loads, Path("automatic/qwen.jsonl").read_text().splitlines())
    }
    assert len(qr) == 336
    result = {}
    for key, v in zip(records, answers):
        name = key["id"]
        q = qr[name]
        assert (q["xy"] == v[1:3]).all()
        p = np.cumsum(q["prob"][:3])[::-1]
        result[name] = (v[1:3] / 100.0, v[3:] / 100.0, p)
    return result


def targets(mask, cc, click, point, allowed, far):
    # The first point, proposed second point and exclusion are fixed by vision models.
    ux, uy = index(click)
    vx, vy = index(point)
    first = bool(mask[uy, ux])
    lab, count = nd.label(mask, CC)
    sizes = np.bincount(lab.ravel(), minlength=count + 1)
    excluded = np.bincount(lab[~allowed], minlength=count + 1)
    eligible = (sizes >= 9) & (excluded == 0)
    eligible[0] = False
    strict = (
        eligible & (sizes >= 18) & (np.bincount(lab[~far], minlength=count + 1) == 0)
    )

    def bits(z):
        any_region = bool(z.any())
        both = any_region and first and cc > 1
        return [any_region, both, both and z[lab[vy, vx]]]

    return np.array([bits(eligible), bits(strict)], float), [first, mask.any()]


def records(confirm=False):
    answer = judgments()
    folder = ROOT / "confirm" if confirm else ROOT
    m = dict(np.load(folder / "marks.npz"))
    opt = dict(np.load(folder / "options.npz"))
    seg = dict(np.load(folder / "segments.npz"))
    firstj = 0 if confirm else 6
    assert np.array_equal(opt["ids"], seg["ids"])
    forecast = {
        r["id"]: r["codex1"][:2]
        for r in map(
            json.loads, (folder / "qwen_review.jsonl").read_text().splitlines()
        )
    }
    all = []
    for j, photo in enumerate(opt["ids"]):
        if photo not in answer:
            continue
        second, reader, qwen = answer[photo]
        first = opt["points"][j, firstj]
        sam = seg["auto"][j, firstj]
        allowed = allow(first, sam)
        u, v = index(first)
        filled = sam.copy()
        filled[v, u] = True
        far = nd.distance_transform_edt(~filled) >= 8
        x, y = index(second)
        # A proposed pair cannot hit two separated components if its second point is excluded.
        allowed_pair = allowed[y, x]
        feats = np.array(
            [
                *reader,
                *qwen,
                *forecast[photo],
                float(opt["confidence"][j] == 2),
                float(opt["confidence"][j] == 0),
                sam.mean(),
                np.linalg.norm(first - second),
                np.linalg.norm(first - 0.5),
                np.linalg.norm(second - 0.5),
                float(allowed_pair),
            ]
        )
        item = dict(
            id=photo,
            features=feats,
            reader=reader,
            qwen=qwen,
            valid_pair=allowed_pair,
            people={},
        )
        for panel in range(4):
            ii = np.flatnonzero((m["panel"] == panel) & (m["id"] == photo))
            assert len(ii)
            vals = [
                targets(m["mask"][i], m["components"][i], first, second, allowed, far)
                for i in ii
            ]
            bits, valid = map(np.array, zip(*vals))
            item["people"][panel] = dict(
                worker=m["worker"][ii], bit=bits[:, 0], strict=bits[:, 1], initial=valid
            )
        all.append(item)
    assert len(all) == (80 if confirm else 256)
    return all
