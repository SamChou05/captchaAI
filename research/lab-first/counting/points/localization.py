"""Count-conditioned spatial agreement and retrospective one-point completion."""

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from penguins import WORK, points
from replay import layout, residual, single_point


def read(name):
    fname = Path(name + ".jsonl")
    with fname.open() if fname.exists() else gzip.open(str(fname) + ".gz", "rt") as f:
        rows = list(map(json.loads, f))
    records = {r["id"]: r for r in rows}
    assert len(rows) == len(records)
    return records


def interval(scores, groups):
    _, group = np.unique(groups, return_inverse=True)
    sums = np.bincount(group, weights=scores)
    count = np.bincount(group)
    draw = np.random.default_rng(71).integers(len(count), size=(4000, len(count)))
    boot = sums[draw].sum(1) / count[draw].sum(1)
    return (100 * np.percentile(boot, [2.5, 97.5])).tolist()


def load():
    dino = read("dino")
    molmo = read("molmo_original")
    known = read("molmo_known")
    rows = json.loads((WORK / "pixmo.json").read_text()) + json.loads((WORK / "penguins.json").read_text())
    assert set(known) == {r["id"] for r in rows if len(r["ref"]) > 1}
    assert set(molmo) == {r["id"] for r in rows}
    for i, r in enumerate(rows):
        size = np.array([r["width"], r["height"]])
        det = dino[r["id"]]
        r["boxes"] = np.array(det["boxes"]) * np.tile(size, 2)
        r["score"] = np.array(det["score"])
        r["molmo"] = points(molmo[r["id"]]["xy"])
        r["known"] = points(known[r["id"]]["xy"]) if r["id"] in known else r["molmo"]
        r["ref"] = points(r["ref"])
        if r["task"] == "pixmo":
            r["masks"] = np.load(WORK / "masks" / (r["id"] + ".npz"))["masks"]
            r["rad"] = np.linalg.norm(size) * 0.05
        r["group"] = r["site"][:4] if r["task"] == "penguin" else r["id"]
    return rows


def hits(row, xy, indices):
    src = points(xy)
    if "masks" in row:
        x, y = np.floor(src).astype(int).T
        x = x.clip(0, row["width"] - 1)
        y = y.clip(0, row["height"] - 1)
        return row["masks"][indices][:, y, x].T
    return cdist(src, row["ref"][indices]) <= row["rad"]


def correct(row, xy, indices):
    good = hits(row, xy, indices)
    i, j = linear_sum_assignment(~good)
    return good[i, j].sum()


def full(rows):
    def stats(mode):
        count = exact = valid_points = total_points = missing_one = missing_two = wrong = 0
        all_matches = gt_total = 0
        for r in rows:
            k = len(r["ref"])
            picks = {
                "molmo": r["molmo"],
                "molmo_given_count": r["known"],
                "dino_given_count": r["boxes"][:k, :2],
                "molmo_then_dino_if_wrong_count": r["molmo"] if len(r["molmo"]) == k else r["boxes"][:k, :2],
                "provided_points": r["ref"],
            }[mode]
            n = correct(r, picks, list(range(k)))
            all_matches += int(n)
            gt_total += k
            if n < len(picks):
                wrong += 1
            elif k - n == 1:
                missing_one += 1
            elif k - n == 2:
                missing_two += 1
            if len(picks) == k:
                count += 1
                exact += int(n == k)
                valid_points += int(n)
                total_points += k
        return dict(
            trials=len(rows),
            count_pass=count,
            all_localized=exact,
            points_on_count_pass=total_points,
            valid_points_on_count_pass=valid_points,
            all_matches=all_matches,
            gt_total=gt_total,
            repairable_by_one_extra=missing_one,
            repairable_by_two_extra=missing_two,
            wrong_present=wrong,
        )

    return {
        m: stats(m)
        for m in (
            "molmo",
            "molmo_given_count",
            "dino_given_count",
            "molmo_then_dino_if_wrong_count",
            "provided_points",
        )
    }


def automatic(row, anchors):
    # A strong comparator with the known count: find the single unmatched
    # Molmo point, falling back to the next unused ranked DINO box.
    remaining = residual(row["molmo"], anchors, row["rad"])
    boxes = row["boxes"]
    dist = np.abs(boxes[:, None, :2] - anchors)
    within = np.all(dist <= boxes[:, None, 2:] / 2, axis=2)
    clear = ~(within | (np.linalg.norm(dist, axis=2) <= row["rad"])).any(1)
    index = clear.argmax()
    det = boxes[index, :2]
    known = residual(row["known"], anchors, row["rad"])
    hybrid = remaining[0] if len(remaining) == 1 else (known[0] if len(known) == 1 else det)
    return dict(dino=det, hybrid=hybrid)


def corrections(rows):
    # One hidden unknown at the same location in both conditions. The two-
    # response variant converts a visible mark to a hidden audit anchor.
    results = []
    for row in rows:
        ref = row["ref"]
        hidden, shown = layout(row, 1)
        anchors = ref[shown]
        autos = automatic(row, anchors)

        def success(p):
            return float(hits(row, [p], hidden)[0, 0])

        stats = {model: success(p) for model, p in autos.items()}
        for m in (1, 2):
            missing, visible = layout(row, m)
            submitted = [single_point(obs, ref, missing, visible, row["rad"]) for obs in row["observers"]]
            accepted = [p for p in submitted if p is not None]
            supplied = sum(success(p) for p in accepted)
            fallback = stats["hybrid"]
            stats[f"accepted{m}"] = len(accepted) / len(submitted)
            stats[f"usable{m}"] = supplied / len(submitted)
            stats[f"corrected{m}"] = (supplied + (len(submitted) - len(accepted)) * fallback) / len(submitted)
            stats[f"fixed{m}"] = (1 - fallback) * supplied / len(submitted)
            stats[f"spoiled{m}"] = fallback * (len(accepted) - supplied) / len(submitted)
        results.append(stats)
    by = {k: np.array([r[k] for r in results]) for k in results[0]}
    groups = [r["group"] for r in rows]
    return dict(
        crops=len(rows),
        site_groups=len(set(groups)),
        estimated_pct={k: 100 * a.mean() for k, a in by.items()},
        delta_over_hybrid={
            str(j): dict(
                pp=100 * np.mean(by[f"corrected{j}"] - by["hybrid"]),
                interval=interval(by[f"corrected{j}"] - by["hybrid"], groups),
            )
            for j in (1, 2)
        },
    )


def natural_deficits(rows):
    # Actual model proposals go on screen. Reuse original volunteer positions
    # only for an offline subtraction. Include erroneous prefilled marks.
    outcomes = []
    for row in rows:
        k = len(row["ref"])
        initial = row["molmo"]
        if len(initial) != k - 1:
            continue

        def exact(point):
            return correct(row, np.vstack([initial, point]), list(range(k))) == k

        model = automatic(row, initial)["hybrid"]
        valid = correct(row, initial, list(range(k))) == len(initial)
        responses = [residual(obs, initial, row["rad"]) for obs in row["observers"]]
        accepted = [r for r in responses if len(r) == 1]
        outcomes.append(
            dict(
                id=row["id"],
                valid=bool(valid),
                automatic=bool(exact(model)),
                total=len(responses),
                accepted=len(accepted),
                completed=int(sum(exact(p) for p in accepted)),
            )
        )
    return outcomes


def alternatives(row, anchors, det):
    k = len(anchors) + 1
    full = np.asarray(det["boxes"]).reshape(-1, 4)[:k, :2] * [row["width"], row["height"]]
    original = automatic(row, anchors)
    proposals = {key: val for key, val in original.items()}
    qualified = []
    systems = [
        ("point", row["molmo"]),
        ("count_prompt", row["known"]),
        ("tile", row["boxes"][:k, :2]),
        ("context", full),
    ]
    for method, coords in systems:
        proposals[method] = original["hybrid"]
        if len(coords) == k:
            cost = cdist(anchors, coords)
            a, b = linear_sum_assignment(cost)
            proposals[method] = np.delete(coords, b, axis=0)[0]
            qualified.append((cost[a, b].mean(), proposals[method]))
    proposals["anchor_fit"] = min(qualified, key=lambda t: t[0])[1] if qualified else original["hybrid"]
    options = np.stack(list(proposals.values()))
    support = np.zeros(len(options))
    for _, xy in systems:
        if len(xy):
            support += np.exp(-0.5 * (cdist(options, xy).min(1) / row["rad"]) ** 2)
    proposals["agreement"] = options[support.argmax()]
    return proposals


def all_targets(rows):
    # Integrate over every possible hidden target, scoring each frame equally.
    # Choose the policy on the other location groups only.
    context = read("dino_full")
    scores = []
    gains = []
    groups = np.array([r["group"] for r in rows])
    for row in rows:
        hits = []
        deltas = []
        refs = row["ref"]
        for i, target in enumerate(refs):
            anchors = np.delete(refs, i, axis=0)
            alternatives_xy = alternatives(row, anchors, context[row["id"]])
            names = list(alternatives_xy)
            possible = np.stack(list(alternatives_xy.values()))
            accurate = np.linalg.norm(possible - target, axis=1) <= row["rad"]
            hits.append(accurate)
            clicked = [residual(a, anchors, row["rad"]) for a in row["observers"]]
            accepted = [c[0] for c in clicked if len(c) == 1]
            useful = sum(np.linalg.norm(x - target) <= row["rad"] for x in accepted)
            deltas.append((useful - accurate * len(accepted)) / len(clicked))
        gains.append(np.mean(deltas, axis=0))
        scores.append(np.mean(hits, axis=0))
    gains = np.stack(gains)
    scores = np.stack(scores)
    chosen = np.array([scores[groups != g].mean(0).argmax() for g in groups])
    hit = np.take_along_axis(scores, chosen[:, None], 1).ravel()
    update = np.take_along_axis(gains, chosen[:, None], 1).ravel()
    return dict(
        crops=len(rows),
        locations=sum(len(r["ref"]) for r in rows),
        effect_by_policy={
            tag: dict(pp=100 * gains[:, j].mean(), interval=interval(gains[:, j], groups))
            for j, tag in enumerate(names)
        },
        automatic_policies_pct=dict(zip(names, 100 * scores.mean(0))),
        selected_auto_pct=100 * hit.mean(),
        with_count_gated_tap_pct=100 * np.mean(hit + update),
        change_pp=100 * update.mean(),
        interval_pp=interval(update, groups),
    )


def main():
    datasets = load()
    peng = [r for r in datasets if r["task"] == "penguin"]
    pixmo = [r for r in datasets if r["task"] == "pixmo"]
    output = dict(
        penguins=full(peng),
        simulated_correction=corrections(peng),
        all_targets=all_targets(peng),
        natural_deficits=natural_deficits(peng),
    )
    for scale in (0.5, 2):
        changed = [dict(r, rad=r["rad"] * scale) for r in peng]
        output["radius_x" + str(scale)] = all_targets(changed)
    for name, cond in [
        ("absent", lambda r: len(r["ref"]) == 0),
        ("single", lambda r: len(r["ref"]) == 1),
        ("multiple", lambda r: len(r["ref"]) > 1),
    ]:
        output["pixmo_" + name] = full([r for r in pixmo if cond(r)])
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
