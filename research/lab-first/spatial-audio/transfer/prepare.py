"""Aggregate the specialist predictions to features and synthetic labels."""

import numpy as np
from common import DIRECTIONS, angle, unit
from fetch import BACKGROUND
from render import NFFT, load_filters, rfft, signature
from verify import masks


def cue_quality(heads):
    rows = signature(
        rfft(np.stack([load_filters(h) for h in heads])[..., None, :], n=NFFT)
    )
    templates = signature(
        rfft(np.stack([load_filters(h) for h in BACKGROUND])[..., None, :], n=NFFT)
    )
    v = np.einsum("hdc,bkc->hdbk", unit(rows), unit(templates))
    # Each independent head casts one vote for the direction with the closest channel signature.
    guess = DIRECTIONS[v.argmax(axis=-1)]
    err = angle(guess, DIRECTIONS[None, :, None, :])
    return err.mean(axis=-1)


def specialist():
    data = np.load("specialist.npz")
    heads = data["heads"]
    points = data["points"].astype(float)
    target = DIRECTIONS[None, :, None, :]
    err = angle(target, points)
    response = np.concatenate([err[..., None], points], axis=-1)
    q = response.mean(2)
    stats = np.stack(
        [
            err.std(axis=2) / 90,
            (err < 45).mean(2),
            (target[..., 1] * points[..., 1] > 0).mean(2),
        ],
        axis=-1,
    )
    aux = cue_quality(heads)
    sc = np.array([90.0, 1, 1, 1])
    features = np.concatenate(
        [q / sc, stats, target.squeeze(2) * q[..., 1:], aux[..., None] / 90.0], axis=-1
    )
    out = {"features": features, "bayes": q, "cue": aux}
    for name, valid in [
        ("side", target[..., 1] * points[..., 1] > 0),
        ("45", err < 45),
    ]:
        for tag, mask in [("pass", valid), ("fail", ~valid)]:
            # One population-average pseudo-response regularizes conditioning on tiny simulated bins.
            out[name + tag] = ((response * mask[..., None]).sum(axis=2) + q) / (
                mask.sum(axis=2)[..., None] + 1
            )
    np.savez_compressed("features.npz", heads=heads, **out)


def prepare():
    d = dict(np.load("trials.npz"))
    bank = np.load("features.npz")
    index = d["index"]
    h = np.searchsorted(bank["heads"], d["head"])
    assert np.array_equal(bank["heads"][h], d["head"])
    q = DIRECTIONS[index]
    t = d["human"]
    y = np.column_stack([angle(t, q), t])
    p = d["method"] == "u"
    extra = bank["features"][h, index]
    i, j = np.triu_indices(3)
    x = np.column_stack([q, q[:, i] * q[:, j], abs(q[:, 1]), p, extra])
    elig, ok = masks(d)
    labels = {"human": y, "bayes": bank["bayes"][h, index]}
    for name in ["side", "45"]:
        status = np.where(
            ok[name]["human"][:, None],
            bank[name + "pass"][h, index],
            bank[name + "fail"][h, index],
        )
        labels[name + "bit"] = status
        labels[name + "hybrid"] = np.where(ok[name]["human"][:, None], y, status)
    return d, x, labels, bank["cue"][h, index], elig, ok


if __name__ == "__main__":
    specialist()
