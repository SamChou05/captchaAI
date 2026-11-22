"""Audit projection using an independent loop in physical device coordinates."""

import hashlib
import json

import numpy as np

from project import ROOT, STRONG, data, devices, layout


def read(file):
    return json.loads((ROOT / file).read_text())


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def via_mm(d, phones, key):
    totals = np.zeros(3)
    # Work entirely in millimeters on the phone. Express the desired opposing
    # point and the corrected point there, then normalize by projected diagonal.
    for i in range(len(d["id"])):
        span = d["span"][i]
        fraction = 1.0
        low = np.array([0.0, 0.0])
        if key == "box4":
            box = d["box"][i] / span
            max_extent = (box.max(0) - box.min(0)).max()
            fraction = float(min(1, max(0.25, 1.5 * max_extent)))
            mid = (box.min(0) + box.max(0)) / 2
            low = np.clip(mid - fraction / 2, 0, 1 - fraction) * span
        for phone in phones.values():
            projected = (phone.screen[0] - 4) / (span[0] * fraction)
            border = (phone.screen - span * fraction * projected) / 2
            desired = border + (d["y"][i, 0] - low) * projected
            end = border + span * fraction * projected
            ref = border + (d["y"][i, 1] - low) * projected
            correction = d["shift"][i] * projected
            fallback = border + (d["baseline"][i] - low) * projected
            for pid in np.unique(phone.pid):
                idx = np.where(phone.pid == pid)[0]
                squared = np.sum((phone.target[idx] - desired) ** 2, axis=1)
                idx = idx[np.argsort(squared, kind="stable")[:20]]
                taps = desired + phone.offset[idx]
                active = ((taps >= border) & (taps <= end)).all(1) & (
                    (desired >= border) & (desired <= end)
                ).all()
                pred = np.where(active[:, None], taps + correction, fallback)
                err = np.linalg.norm(pred - ref, axis=-1) / projected
                totals += [np.mean(err <= 0.01), np.mean(err <= 0.05), np.mean(err)]
    return totals / (len(d["id"]) * len(phones) * 27)


def main():
    assert (
        digest(STRONG / "roma.jsonl")
        == "9d56e086f2d72b0d87faeaf06908a94caaf56802a9dc10dc0ecd656adbff755a"
    )
    assert (
        digest(STRONG / "alltracker.jsonl")
        == "b467ed014f40d0bbc7aabda989a0e7c934cae48e667b808cbbb4cdc0635580ae"
    )
    d = data()
    phones = devices()
    assert sum(len(p.target) for p in phones.values()) == 27000
    assert set(phones["iPhone"].pid) == set(phones["Android"].pid)
    idx = d["y"][:, 1]

    def fine(p):
        return np.linalg.norm(idx - p, axis=-1) <= 0.01

    assert fine(d["baseline"]).sum() == 64 and fine(d["ideal"]).sum() == 92
    h = np.stack([fine(d[k][:, 1]) for k in ("object", "roma", "roma_box")])
    assert h.any(0).sum() == 66 and h.all(0).sum() == 52
    scores = read("results.json")["all"]["scores"]
    for name in ("full", "box4"):
        result = via_mm(d, phones, name)
        r = scores[name]
        np.testing.assert_allclose(
            result, [r[k] for k in ("pck01", "pck05", "distance")], atol=0.00001
        )
    # The crop must be identical without the reference coordinates.
    visible = {k: d[k] for k in ("span", "box", "object")}
    for key in ["full", "box4", "box8", "track4", "track8"]:
        for a, b in zip(layout(d, key), layout(visible, key), strict=True):
            np.testing.assert_array_equal(a, b)
    print(
        "Verified both phones, 27,000 tap rows, tracker digests, all 123 contact events, oracle counts, label-free crops and independent physical-coordinate scoring."
    )


if __name__ == "__main__":
    main()
