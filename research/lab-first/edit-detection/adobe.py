"""Evaluate post-edit inspection on the original PAL4Inpaint val/test split."""

import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.special import log_softmax

# Named Places scene categories for ordinary indoor, garden and travel photos.
CATEGORIES = """
alcove alley apartment_building_outdoor aquarium arch art_gallery artists_loft
atrium_public attic balcony_exterior bamboo_forest banquet_hall barn bazaar_outdoor
beach beach_house bedroom boardwalk boat_deck boathouse bookstore botanical_garden
bow_window_indoor bridge butte cabin_outdoor campsite canal_natural canal_urban
canyon castle chalet closet coast corridor cottage courtyard creek crosswalk
desert_road desert_sand desert_vegetation diner_outdoor dining_hall dining_room
downtown driveway entrance_hall field_cultivated field_road fishpond flea_market_indoor
forest_path forest_road fountain garage_indoor garage_outdoor gazebo_exterior
general_store_outdoor glacier golf_course greenhouse_indoor grotto harbor hardware_store
hayfield home_office home_theater hotel_outdoor house ice_cream_parlor ice_floe
iceberg inn_outdoor japanese_garden kitchen lake_natural lawn library_outdoor lighthouse
living_room lobby mansion market_indoor marsh mezzanine mountain mountain_snowy
natural_history_museum ocean office_building office_cubicles orchard palace park
pasture pavilion picnic_area pier plaza pond porch promenade rainforest reception
recreation_room residential_neighborhood restaurant restaurant_patio river rock_arch
roof_garden rope_bridge science_museum shed shopping_mall_indoor ski_resort ski_slope
sky snowfield staircase storage_room supermarket sushi_bar swamp swimming_pool_indoor
topiary_garden tower tree_farm valley vegetable_garden viaduct vineyard volcano
waterfall watering_hole wave wheat_field wind_farm windmill yard zen_garden
"""
SCENES = set(CATEGORIES.split())


def block_sum(x):
    return x.reshape(8, 64, 8, 64).sum((1, 3)).ravel()


def ordinary(file):
    return Path(file).name[2:].rsplit("_", 1)[0] in SCENES


def predict(model, image):
    x = (image - np.array([123.675, 116.28, 103.53], np.float32)) / np.array(
        [58.395, 57.12, 57.375], np.float32
    )
    with torch.inference_mode():
        logits = model(torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0))
        return logits.softmax(1)[0, 1].numpy().astype(float)


def extract(archive, split, model):
    prefix = f"{split}/images/"
    files = sorted(
        Path(p).name
        for p in archive.namelist()
        if p.startswith(prefix) and p.endswith(".png")
    )
    records = []
    for file in files:
        if not ordinary(file):
            continue

        def read(folder, file=file):
            return np.array(
                Image.open(io.BytesIO(archive.read(f"{split}/{folder}/{file}")))
            )

        image = read("images")
        hole = read("masks") > 0
        marked = read("labels") > 0
        assert image.shape == (512, 512, 3) and hole.shape == marked.shape == (512, 512)
        outside = int((marked & ~hole).sum())
        marked &= hole
        assert hole.any()
        p = predict(model, image)
        peak = p.argmax()
        mass = block_sum(hole)
        pred = block_sum(hole * p)
        assert pred.sum() > 0
        # Four fixed tile features. Use known hole only on the lab side.
        avg_p = pred / np.maximum(mass, 1)
        top_p = (hole * p).reshape(8, 64, 8, 64).max((1, 3)).ravel()
        depth = block_sum(distance_transform_edt(hole)) / np.maximum(mass, 1)
        dy, dx = np.gradient(image.mean(2))
        gradient = block_sum(np.hypot(dx, dy) * hole) / np.maximum(mass, 1)
        features = np.stack(
            [
                np.log(np.maximum(avg_p, 1e-8)),
                top_p,
                np.log1p(depth),
                np.log1p(gradient),
            ],
            axis=-1,
        )
        records.append(
            {
                "file": file,
                "outside": outside,
                "hole": mass,
                "expert": block_sum(marked),
                "pred": pred,
                "features": features,
                "center": hole[256, 256],
                "hit": hole.flat[peak],
                "defect": marked.flat[peak],
            }
        )
    return {k: np.asarray([r[k] for r in records]) for k in records[0]}


def describe(data):
    area = data["hole"].sum(1)
    defect = data["expert"].sum(1)
    hit = data["hit"]
    return {
        "n": len(hit),
        "with_mark": int((defect > 0).sum()),
        "outside_pixels": int(data["outside"].sum()),
        "chance": float(area.mean() / 512**2),
        "center": int(data["center"].sum()),
        "peak_mask": int(hit.sum()),
        "peak_defect": int(data["defect"].sum()),
        "uniform_inside_given_accepted": float((defect[hit] / area[hit]).mean()),
        "peak_mask_when_no_mark": int(hit[defect == 0].sum()),
    }


def normalize(x):
    return x / x.sum(1, keepdims=True)


def prepare(data):
    pos = data["expert"].sum(1) > 0
    return (
        np.log(np.maximum(normalize(data["pred"][pos]), 1e-30)),
        normalize(data["expert"][pos]),
        normalize(data["hole"][pos]),
        data["features"][pos],
    )


def fit(logp, features, target):
    def objective(w):
        log_pred = log_softmax(logp + features @ w, axis=1)
        penalty = 0.05
        loss = -(target * log_pred).sum() / len(target) + penalty * (w @ w) / 2
        grad = (
            np.einsum("ij,ijk->k", np.exp(log_pred) - target, features) / len(target)
            + penalty * w
        )
        return loss, grad

    result = minimize(objective, np.zeros(features.shape[-1]), jac=True, method="BFGS")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def evaluate(train, test):
    a, target, hole, x = prepare(train)
    b, gold, _, y = prepare(test)

    def score(logprob):
        ce = -(gold * logprob).sum(1)
        capture = gold[np.arange(len(gold)), logprob.argmax(1)]
        return np.column_stack([ce, capture])

    rng = np.random.default_rng(55883)
    raw = score(b)
    out = {"native": raw.mean(0).tolist(), "best_tile": float(gold.max(1).mean())}
    draws = rng.integers(len(gold), size=(5000, len(gold)))
    for count in (16, 64):
        scores = {
            name: []
            for name in ["paint_point", "specialist_point", "hole_point", "dense_paint"]
        }
        for _ in range(100):
            ix = rng.choice(len(a), count, replace=False)
            u = rng.random(count)
            for name, dist in [
                ("paint_point", target),
                ("specialist_point", np.exp(a)),
                ("hole_point", hole),
                ("dense_paint", target),
            ]:
                labels = dist[ix]
                if name != "dense_paint":
                    tile = (labels.cumsum(1) < u[:, None]).sum(1)
                    labels = np.eye(64)[tile]
                w = fit(a[ix], x[ix], labels)
                scores[name].append(score(log_softmax(b + y @ w, axis=1)))
        averages = {k: np.mean(v, axis=0) for k, v in scores.items()}
        out[str(count)] = {k: v.mean(0).tolist() for k, v in averages.items()}
        for k, base in [
            ("native", raw),
            ("specialist_point", averages["specialist_point"]),
        ]:
            delta = averages["paint_point"] - base
            out[str(count)]["paint_minus_" + k] = {
                "delta": delta.mean(0).tolist(),
                "ci": np.quantile(
                    delta[draws].mean(1), [0.025, 0.975], axis=0
                ).tolist(),
            }
    return out


def main(folder):
    torch.set_num_threads(2)
    model = torch.jit.load(str(folder / "pal.pt"), map_location="cpu").eval()
    with ZipFile(folder / "paldata.zip") as archive:
        train = extract(archive, "val", model)
        test = extract(archive, "test", model)
        training_files = {
            Path(p).name
            for p in archive.namelist()
            if p.startswith("train_subset/images/")
        }
    assert not set(test["file"]) & (set(train["file"]) | training_files)
    print(
        json.dumps(
            {
                "validation": describe(train),
                "test": describe(test),
                "metrics": ["cross_entropy_nats", "captured_fraction"],
                "transfer": evaluate(train, test),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
