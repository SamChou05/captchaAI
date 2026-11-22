"""Offline paired next-click audit and application-held-out reranking."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
REPEATS = 200
SEED = 1816


def load(path):
    return json.loads((CACHE / path).read_text())


def keyed(values):
    values = list(values)
    mapped = {v["id"]: v for v in values}
    assert len(values) == len(mapped) == 1581
    return mapped


def inside(point, box):
    point = np.asarray(point)
    return np.all((box[:2] <= point) & (point <= box[2:]), axis=-1)


def nearest(point, clicks):
    return np.argmin(
        np.sum((np.asarray(point)[..., None, :] - clicks) ** 2, axis=-1), axis=-1
    )


def confidence(candidate):
    v = candidate["verdict"]
    return (1 if v["match"] else -1) * v["confidence"] / 100


def examples(use_zoom_candidate=False):
    annotations = keyed(v for p in sorted(CACHE.glob("anno-*.json")) for v in load(p))
    zoom = keyed(load("official_harness_zoom.json")["details"])
    single = keyed(load("official_harness_single.json")["details"])
    raw = keyed(
        v
        for p in sorted(CACHE.glob("bbon_full_shard[0-9].json"))
        for v in load(p)["predictions"]
    )
    assert raw.keys() == annotations.keys() == zoom.keys() == single.keys()
    rows = []
    for key in sorted(raw):
        trace, annotation, zoom_run, single_run = (
            raw[key],
            annotations[key],
            zoom[key],
            single[key],
        )
        box = np.array(annotation["bbox"])
        assert zoom_run["bbox"] == single_run["bbox"] == annotation["bbox"]
        assert (
            zoom_run["prompt_to_evaluate"]
            == annotation["instruction"]
            == single_run["prompt_to_evaluate"]
        )
        assert zoom_run["application"] == annotation["application"]
        for run in (single_run, zoom_run):
            assert inside(run["pred"], box) == (run["correctness"] == "correct")
        candidates = sorted(trace.get("candidates", []), key=lambda x: -x["size"])[:2]
        if len(candidates) < 2:
            continue
        assert (
            trace["instruction"] == annotation["instruction"]
            and trace["img_size"] == annotation["img_size"]
        )
        scale = np.array(annotation["img_size"]) / 1000
        clicks = np.array([e["xy"] for e in candidates]) * scale
        greedy = np.array(trace["greedy"]) * scale
        scores = np.array([confidence(e) for e in candidates])
        near, far = 0, 1
        extra = []
        if use_zoom_candidate:
            # Keep the more distant original proposal as the alternative.
            near = nearest(zoom_run["pred"], clicks)
            far = 1 - near
            clicks = np.array([zoom_run["pred"], clicks[far]])
            extra = [
                1 - 2 * nearest(single_run["pred"], clicks),
                np.linalg.norm(
                    np.array(zoom_run["pred"]) / scale - candidates[near]["xy"]
                )
                / 1000,
            ]
        scores = scores[[near, far]]
        features = [
            (candidates[near]["size"] - candidates[far]["size"]) / 11,
            scores[0] - scores[1],
            *extra,
            1 - 2 * nearest(greedy, clicks),
        ]
        valid = inside(clicks, box).astype(int)
        # The same point-to-choice conversion applies to the two point labels.
        auto_point = zoom_run["pred"]
        model_choice = nearest(auto_point, clicks)
        center_choice = nearest((box[:2] + box[2:]) / 2, clicks)
        corners = [[x, y] for x in box[::2] for y in box[1::2]]
        labels = [valid[0] - valid[1], 1 - 2 * center_choice, 1 - 2 * model_choice]
        controls = dict(
            default=valid[0],
            verifier_pair=valid[scores.argmax()],
            automatic_point_choice=valid[model_choice],
            expert_center_choice=valid[center_choice],
            any_valid=valid.max(),
            every_valid_tap_maps_to_hit=valid[nearest(corners, clicks)].min(),
            direct_zoom=inside(zoom_run["pred"], box),
            direct_single=inside(single_run["pred"], box),
            original_greedy=inside(greedy, box),
        )
        rows.append(
            dict(
                id=key,
                app=annotation["application"],
                image=annotation["img_filename"],
                prompt=annotation["instruction"],
                clicks=clicks.tolist(),
                expert_box=box.tolist(),
                auto_point=auto_point,
                features=features,
                labels=labels,
                valid=valid,
                controls=controls,
            )
        )
    all_results = {
        k: sum(v["correctness"] == "correct" for v in run.values())
        for k, run in [("direct_zoom", zoom), ("direct_single", single)]
    }
    return rows, all_results


def interval(diff, apps):
    """Paired bootstrap of held-out applications, conditional on predictions."""
    groups = np.unique(apps)
    ids = np.random.default_rng(SEED).integers(len(groups), size=(5000, len(groups)))
    totals = np.array([diff[apps == g].sum() for g in groups])
    ns = np.array([(apps == g).sum() for g in groups])
    draw = totals[ids].sum(axis=1) / ns[ids].sum(axis=1)
    return dict(
        points=float(100 * diff.mean()),
        ci95_points=(100 * np.quantile(draw, [0.025, 0.975])).tolist(),
    )


def estimate(rows, apps, n):
    x = np.array([r["features"] for r in rows])
    y = np.array([r["labels"] for r in rows])
    v = np.array([r["valid"] for r in rows])
    pred = np.zeros((REPEATS, len(rows), 3))
    rng = np.random.default_rng(SEED)
    for group in np.unique(apps):
        train = np.flatnonzero(apps != group)
        test = np.flatnonzero(apps == group)
        for i in range(REPEATS):
            selected = rng.permutation(train)[:n]
            assert len(selected) == n
            mu = x[selected].mean(axis=0)
            sd = x[selected].std(axis=0)
            sd[sd < 1e-8] = 1
            fit = (x[selected] - mu) / sd
            target = y[selected]
            beta = np.linalg.solve(
                fit.T @ fit + 4 * np.eye(fit.shape[1]),
                fit.T @ (target - target.mean(axis=0)),
            )
            score = ((x[test] - mu) / sd) @ beta + target.mean(axis=0)
            pred[i, test] = v[test[:, None], (score < 0).astype(int)]
    per_case = pred.mean(axis=0)
    return dict(
        n_per_fold=n,
        rates=dict(
            zip(
                ["expert_pair", "expert_center", "automatic_point"],
                per_case.mean(axis=0),
            )
        ),
        pair_vs_auto=interval(per_case[:, 0] - per_case[:, 2], apps),
        center_vs_auto=interval(per_case[:, 1] - per_case[:, 2], apps),
        pair_vs_default=interval(per_case[:, 0] - v[:, 0], apps),
        draw_sd_pair_vs_auto_points=float(
            np.std((pred[:, :, 0] - pred[:, :, 2]).mean(axis=1)) * 100
        ),
    )


def experiment(use_zoom_candidate):
    rows, all_results = examples(use_zoom_candidate)
    apps = np.array([r["app"] for r in rows])
    valid = np.array([r["valid"] for r in rows])
    assert len(rows) == 502
    controls = {
        k: np.array([r["controls"][k] for r in rows], dtype=int)
        for k in rows[0]["controls"]
    }
    result = dict(
        n_source=1581,
        all_cases_hits=all_results,
        n_tasks=len(rows),
        unique_image_paths=len({r["image"] for r in rows}),
        applications=list(np.unique(apps)),
        valid_count_distribution=np.bincount(valid.sum(axis=1), minlength=3).tolist(),
        direct_hits={k: int(t.sum()) for k, t in controls.items()},
        max_minus_direct_zoom=interval(
            controls["any_valid"] - controls["direct_zoom"], apps
        ),
        human_choice_vs_automatic_choice=interval(
            controls["any_valid"] - controls["automatic_point_choice"], apps
        ),
        pair_rescues_zoom_miss=int(
            ((controls["any_valid"] == 1) & (controls["direct_zoom"] == 0)).sum()
        ),
        seed=SEED,
        repeats=REPEATS,
        experiments=[estimate(rows, apps, n) for n in [5, 20, 100]],
    )
    result["illustrations"] = [
        {k: r[k] for k in ["id", "prompt", "clicks", "expert_box", "auto_point"]}
        for r in rows
        if r["id"] in ["macos_common_macos_2", "powerpoint_windows_68"]
    ]
    return result


def released_ab():
    result = {}
    for bench in ["ssp", "osw", "i2e"]:
        old, new = (
            load(pre + bench + "_single.json")["predictions"] for pre in ["v1_", ""]
        )
        assert len(old) == len(new)
        assert all(
            a["id"] == b["id"] and a["instruction"] == b["instruction"]
            for a, b in zip(old, new)
        )
        a = np.array([v["hit"] for v in old], dtype=int)
        b = np.array([v["hit"] for v in new], dtype=int)
        result[bench] = dict(
            n=len(old),
            old=int(a.sum()),
            new=int(b.sum()),
            gained=int((a < b).sum()),
            lost=int((b < a).sum()),
        )
        if bench == "ssp":
            result[bench]["delta"] = interval(
                b - a, np.array([v["cats"]["category"] for v in old])
            )
    return result


def main():
    result = dict(
        released_ab=released_ab(),
        top_two=experiment(False),
        zoom_and_alternate=experiment(True),
    )
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
