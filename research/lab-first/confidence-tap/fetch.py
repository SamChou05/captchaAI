"""Fetch public unassisted judgments, classifier probabilities and selected noisy images from OSF."""

import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = "https://api.osf.io/v2/nodes/2ntrf/files/osfstorage/"
LEVELS = (80, 95, 110, 125)
HASHES = "98c68bdb2e7c33eda2484a842a2c7a8152f148e406d905f5b9e678baebada0d1"


def request(url, params=None):
    for n in range(4):
        try:
            r = requests.get(url, params=params, timeout=70)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if n == 3:
                raise
            time.sleep(2**n)


def page(folder, i=1):
    url = (
        folder["relationships"]["files"]["links"]["related"]["href"] if folder else ROOT
    )
    return request(url, {"page": i, "page[size]": 100}).json()["data"]


def keyed(records):
    return {v["attributes"]["name"]: v for v in records}


def job(file, row):
    return (
        str(file),
        row["links"]["download"],
        row["attributes"]["extra"]["hashes"]["sha256"],
    )


def download(task):
    path, url, sha = task
    target = Path(path)
    data = target.read_bytes() if target.is_file() else request(url).content
    assert hashlib.sha256(data).hexdigest() == sha, path
    if not target.is_file():
        target.parent.mkdir(exist_ok=True, parents=True)
        part = target.with_suffix(".part")
        part.write_bytes(data)
        part.replace(target)


def manifest():
    tree = keyed(page(None))
    cols = [
        (
            "Behavioral Data",
            "human_only_classification_6per_img_export.csv",
            "Behavioral.csv",
        ),
        (
            "Machine Classifier Predictions",
            "hai_epoch10_model_preds_max_normalized.csv",
            "Machine.csv",
        ),
    ]
    jobs = []
    for folder, name, file in cols:
        task = job(file, keyed(page(tree[folder]))[name])
        download(task)
        jobs.append(task)
    with open("Behavioral.csv") as src:
        wanted = {
            r["image_name"] + ".png"
            for r in csv.DictReader(src)
            if r["image_category"] != "knife"
        }
    assert len(wanted) == 1125
    source = keyed(page(tree["Noisy Images"]))

    def part(pair):
        level, i = pair
        files = keyed(page(source[f"phase_noise_{level:03d}"], i))
        return [
            job(Path("images") / str(level) / name, entry)
            for name, entry in files.items()
            if name in wanted
        ]

    with ThreadPoolExecutor(max_workers=6) as pool:
        for val in pool.map(part, [(v, j) for v in LEVELS for j in range(1, 13)]):
            jobs.extend(val)
    assert len({t[0] for t in jobs}) == 4502
    return jobs


def main():
    saved = Path("manifest.json")
    if saved.exists():
        tasks = json.loads(saved.read_text())
    else:
        tasks = manifest()
        saved.write_text(json.dumps(tasks))
    key = "\n".join(p + " " + sha for p, u, sha in sorted(tasks))
    assert hashlib.sha256(key.encode()).hexdigest() == HASHES
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(download, tasks)):
            if i % 500 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
