"""Rebuild the compact, image-free ConsistencyRank evidence from pinned sources."""

import argparse
import io
import json
import sys
import tarfile
from hashlib import file_digest, sha256
from itertools import chain
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCES = {
    "rank": (
        "bench/consistency_full_rank.jsonl",
        "72e8bbf8f641fa722dc757282f18588da0800702fbbece3274758a4761215027",
    ),
    "prompts": (
        "bench/prompt_data.jsonl",
        "3a5aa7b3e1626dddf9302fffe194cb9edbba47341574b32c23cd2c9b76086244",
    ),
    "images": (
        "bench/images.zip",
        "6dc9eea9932a29cfa9a7b956034dd087f1bf6cee253d6ab6e9df3f337da9d7e2",
    ),
    "train": (
        "paco/consistency_reward_cot/train.json",
        "c2984721631ad1671c8769722a04bd319d129e03061ddb5fa31e22994a95a25e",
    ),
    "train_images": (
        "paco/images/consistency_reward_001.tar.gz",
        "c74f04f9b357ef98b99364b4a207084514c6b625879b8750c9443055bee78aab",
    ),
}
ENCODERS = [
    "clip",
    "color",
    "dino",
    "dino3",
    "dream",
    "dream_dino",
    "dream_syn",
    "resnet",
    "siglip2",
    "texture",
]


def source(root, key):
    file, digest = SOURCES[key]
    path = root / file
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    return path


def rows(root):
    return [json.loads(x) for x in source(root, "rank").read_text().splitlines()]


def image_keys(records):
    return sorted(
        {
            (r["folder"], name)
            for r in records
            for name in [r["ref_image"], *r["comp_images"]]
        }
    )


def extract(root, models, out):
    from PIL import Image

    sys.path.insert(0, str(HERE.parents[1] / "material-choice"))
    import prepare
    from prepare_perceptual import encode as more

    models.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    for filename in [
        "dino.json",
        "dino.safetensors",
        "clip.json",
        "clip.bin",
        "siglip2.safetensors",
        "resnet18.pth",
    ]:
        prepare.download(models / filename, *prepare.FILES[filename])
    items = rows(root)
    keys = image_keys(items)
    images = []
    with ZipFile(source(root, "images")) as z:
        for group, name in keys:
            im = Image.open(io.BytesIO(z.read(f"images/{group}/{name}"))).convert("RGB")
            images.append(im.resize((224, 224), Image.Resampling.BICUBIC))
    index = {k: i for i, k in enumerate(keys)}
    ref = np.array([index[r["folder"], r["ref_image"]] for r in items])
    opt = np.array([[index[r["folder"], k] for k in r["comp_images"]] for r in items])
    for name, x in chain(prepare.encode(models, images), more(models, images)):
        x = x.astype(np.float32)
        x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-10)
        similarity = np.empty((len(ref), 4), dtype=np.float32)
        for i in range(0, len(ref), 32):
            end = i + 32
            similarity[i:end] = np.einsum("id,ijd->ij", x[ref[i:end]], x[opt[i:end]])
        np.save(out / f"affinity_{name}.npy", similarity)
        print("computed", name, flush=True)


def audit(root, items):
    with ZipFile(source(root, "images")) as z:
        ids = {
            k: sha256(z.read(f"images/{k[0]}/{k[1]}")).digest()
            for k in image_keys(items)
        }
    assert len(ids) == len(set(ids.values())) == 1886
    sources = {}
    with tarfile.open(source(root, "train_images"), "r|gz") as t:
        for entry in t:
            if entry.isfile():
                sources[entry.name] = sha256(t.extractfile(entry).read()).digest()
    ordered = {}
    seen = set()
    training = json.loads(source(root, "train").read_text())
    for item in training:
        a, b = [sources[s.removeprefix("images/")] for s in item["images"]]
        answer = item["messages"][1]["content"].strip().lower()
        assert answer.startswith(("yes", "no"))
        label = 1 if answer.startswith("yes") else -1
        ordered[a, b] = label
        seen.update([a, b])
    assert len(ordered) == len(training) == 43943
    own = np.zeros((len(items), 4), dtype=np.int8)
    reverse = np.zeros_like(own)
    image_seen = np.zeros((len(items), 5), dtype=bool)
    for i, r in enumerate(items):
        a = ids[r["folder"], r["ref_image"]]
        image_seen[i, 0] = a in seen
        for j, k in enumerate(r["comp_images"]):
            b = ids[r["folder"], k]
            own[i, j] = ordered.get((a, b), 0)
            reverse[i, j] = ordered.get((b, a), 0)
            image_seen[i, j + 1] = b in seen
    assert not (own.astype(bool) & reverse.astype(bool)).any()
    return {
        "lookup": own,
        "reversed_lookup": reverse,
        "image_seen": image_seen,
        "matching_pngs": len(seen & set(ids.values())),
        "n_pngs": len(ids),
    }


def split(theme):
    bucket = sha256(("lab-first-paco:" + theme).encode()).digest()[0] % 20
    if bucket < 12:
        return "train"
    if bucket < 15:
        return "dev"
    return "test"


def pack(root, affinities, path):
    items = rows(root)
    prompts = {
        r["idx"]: r
        for r in map(json.loads, source(root, "prompts").read_text().splitlines())
    }
    folders = np.array([r["folder"] for r in items])
    theme = [prompts[k]["theme"] for k in folders]
    category = np.array([prompts[k]["category"] for k in folders])
    names = np.array([[r["ref_image"], *r["comp_images"]] for r in items])
    assert all([f[0] for f in row[1:]] == list("0123") for row in names)
    labels = np.array(
        [[4 - r["rank_images"].index(v) for v in r["comp_images"]] for r in items],
        dtype=np.int8,
    )
    same = np.array(
        [
            [r["ref_image"].split("_")[0] == v.split("_")[0] for v in r["comp_images"]]
            for r in items
        ]
    )
    assert np.all(same.sum(axis=-1) == 1)
    features = np.stack(
        [np.load(affinities / f"affinity_{n}.npy") for n in ENCODERS], axis=-1
    ).astype("float32")
    assert features.shape == (3136, 4, 10) and np.isfinite(features).all()
    np.savez_compressed(
        path,
        x=features,
        y=labels,
        origin=same,
        groups=folders,
        theme=np.unique(theme, return_inverse=True)[1],
        partition=[split(t) for t in theme],
        category=category,
        files=names,
        names=ENCODERS,
        **audit(root, items),
    )


def panel(items):
    groups = sorted({r["folder"] for r in items})
    rng = np.random.default_rng(8411)
    ids = [
        int(rng.choice([i for i, r in enumerate(items) if r["folder"] == k]))
        for k in groups
    ]
    shuffle = np.random.default_rng(619)
    shuffle.shuffle(ids)
    return [(i, shuffle.permutation(4).tolist()) for i in ids]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("affinities", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--models",
        type=Path,
        help="Fetch checkpoints and recompute all ten similarities.",
    )
    args = p.parse_args()
    if args.models:
        extract(args.source, args.models, args.affinities)
    pack(args.source, args.affinities, args.output)
