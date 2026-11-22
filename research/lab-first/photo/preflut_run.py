"""Test orientation information using the released PrefLUT checkpoint and fixed episodes."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

BASE = Path("cache/PrefLUT-main")
sys.path.insert(0, str(BASE / "code/src"))
from preflut.data.ppsd import pil_to_tensor, resize_center_crop
from preflut.runtime import edit, load_model


def scene(s):
    return s.replace("D2-", "D1-")


def preference(s, a, b):
    hi = max(a, b)
    lo = min(a, b)
    return (s, lo, hi), (s.split("-")[0], lo, hi), int(a == hi)


def key(row):
    nums = [
        int(Path(row[k + "_image"]).stem.split("_")[-1])
        for k in ["preferred", "non_preferred"]
    ]
    return preference(row["dataset_scene_id"], *nums)


def historical(heldout):
    exact = defaultdict(list)
    general = defaultdict(list)
    users = 0
    with ZipFile("responses.zip") as z:
        for n in z.namelist():
            if not n.startswith("responses/processed/") or not n.endswith(".json"):
                continue
            if Path(n).stem.split("_")[0] in heldout:
                continue
            users += 1
            for s, v in json.loads(z.read(n)).items():
                pair, style, y = preference(s, int(v["prefer"]), int(v["non_prefer"]))
                exact[pair].append(y)
                general[style].append(y)
    assert users == 471

    def probability(row):
        pair, style, y = key(row)
        center = (1 + sum(general[style])) / (2 + len(general[style]))
        p = (sum(exact[pair]) + 8 * center) / (len(exact[pair]) + 8)
        return p if y == 1 else 1 - p

    return probability, set(scene(s) for s, a, b in exact)


def views(records, zip):
    def read(n):
        with zip.open(n) as f:
            im = Image.open(f).convert("RGB")
            return pil_to_tensor(resize_center_crop(im, 256))

    return [
        torch.stack([read(r[k + "_image"]) for r in records])
        for k in ["preferred", "non_preferred"]
    ]


def mse(x, y):
    return ((x - y) ** 2).flatten(1).mean(1)


def measure(x, y, t, u, scale):
    # Edit both candidate inputs, and use their order only for evaluation.
    pp, pn, np_, nn = mse(x, t), mse(x, u), mse(y, t), mse(y, u)
    score = (pn + nn - pp - np_) / (2 * scale)
    db = lambda v: -10 * v.clamp_min(1.0e-12).log10()
    positive = (db(pp) + db(np_)) / 2
    negative = (db(pn) + db(nn)) / 2
    return torch.stack([score, db(np_), positive, negative], dim=1).tolist()


@torch.inference_mode()
def main(chronological=False):
    torch.set_num_threads(3)
    data = list(csv.DictReader((BASE / "code/configs/ppsd_episode.csv").open()))
    prob, allscenes = historical({r["dataset_user_id"] for r in data})
    if chronological:
        from chronology import create

        data = create(data)
    users = defaultdict(lambda: defaultdict(list))
    for r in data:
        users[r["user_id"]][r["role"]].append(r)
    model, decoder, _ = load_model(BASE / "weights/preflut.pt", torch.device("cpu"))
    with (
        ZipFile("img_src.zip") as z,
        open(
            "results/chronological_raw.jsonl"
            if chronological
            else "results/preflut_raw.jsonl",
            "w",
        ) as f,
    ):
        for uid, d in users.items():
            ref = d["reference"]
            qry = d["query"]
            assert len(qry) == 16 and len(ref) == (3 if chronological else 16)
            a, b = views(ref, z)
            t, u = views(qry, z)
            reference_probs = torch.tensor([prob(r) for r in ref])
            # Deterministic style-index tie break. No ties in either episode.
            tie_swap = torch.tensor([key(r)[2] == 1 for r in ref])
            swapped = ((reference_probs < 0.5) | ((reference_probs == 0.5) & tie_swap))[
                :, None, None, None
            ]
            p = torch.where(swapped, b, a)
            q = torch.where(swapped, a, b)
            candidates = {}
            for k in (1, 2, 3) if chronological else (1, 2, 3, 16):
                for name, l, r in [("personal", a, b), ("majority", p, q)]:
                    candidates[name + str(k)] = model.encode_references(
                        l[:k][None], r[:k][None]
                    )
            rev = model.encode_references(b[:1][None], a[:1][None])
            w = reference_probs[0]
            candidates["expected1"] = w * candidates["personal1"] + (1 - w) * rev
            candidates["inverse1"] = rev
            seen = {scene(r["dataset_scene_id"]) for r in ref}
            stats = [
                dict(
                    user=uid,
                    scene=scene(r["dataset_scene_id"]),
                    index=int(r["index"]),
                    ref_overlap=scene(r["dataset_scene_id"]) in seen,
                    train_overlap=scene(r["dataset_scene_id"]) in allscenes,
                    y=key(r)[2],
                    pop_prefer=prob(r),
                    arms={},
                )
                for r in qry
            ]
            img = torch.cat([t, u])
            scale = mse(t, u).clamp_min(1.0e-9)
            metrics = {}
            for name, profile in candidates.items():
                encoded = profile.numpy().tobytes()
                if encoded not in metrics:
                    all_out, _, _ = edit(model, decoder, profile, img)
                    metrics[encoded] = measure(*all_out.chunk(2), t, u, scale)
                for v, m in zip(stats, metrics[encoded]):
                    v["arms"][name] = m
            for r in stats:
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(uid, flush=True)


if __name__ == "__main__":
    main("--chronological" in sys.argv)
