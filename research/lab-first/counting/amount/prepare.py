"""Recover GeckoNum Task 2 menu text and publisher images."""

import csv
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image


def read(root):
    options = defaultdict(dict)
    images = defaultdict(list)
    for file in sorted((root / "annotations").glob("task_2_*.csv")):
        for row in csv.DictReader(file.open()):
            family = (int(row["image_id"].split("_")[1]) - 800) // 3
            for num, option in [
                (int(row["gt_num"]), row["prompt"]),
                (int(row["answer_num"]), row["answer_text"]),
            ]:
                option = option.strip()
                if num in options[family] and options[family][num] != option:
                    assert options[family][num].rstrip(".") == option.rstrip("."), (
                        options[family][num],
                        option,
                    )
                options[family][num] = option
            images[row["model"], row["image_id"], family].append(row)
    for key, menu in options.items():
        if key < 15 and 0 not in menu:
            match = re.match(r"An image with some (.*?) and some (.*?)\.", menu[2])
            menu[0] = f"An image with no {match[1]} and with no {match[2]}."
        assert set(menu) == (set(range(5)) if key < 15 else {0, 2, 3})
    return options, images


def download(row):
    model = row["model"]
    ext = "jpg" if model == "muse_b" else "png"
    url = f"https://storage.googleapis.com/geckonum_t2i_benchmark/{model}/{row['image_id']}.{ext}"
    file = Path(row["image_path"])
    if not file.is_file():
        for attempt in range(4):
            try:
                res = requests.get(url, timeout=25)
                if res.status_code == 404:
                    return None
                res.raise_for_status()
                Image.open(BytesIO(res.content)).verify()
                file.write_bytes(res.content)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise RuntimeError(row["id"]) from None
                time.sleep(1)
    row["checksum"] = hashlib.sha256(file.read_bytes()).hexdigest()
    return row


def main(root, fresh=False, replica=False):
    options, images = read(root)
    Path("images").mkdir(exist_ok=True)
    rows = []
    for (model, image_id, family), ratings in sorted(images.items()):
        if replica:
            if model not in ("imagen_c", "muse_a") or family < 15:
                continue
        elif fresh:
            if model != "dalle_3" or family < 15:
                continue
        elif model not in ["imagen_d", "muse_b"]:
            continue
        assert len({r["annot_id"] for r in ratings}) == 5
        menu = options[family]
        prompt = "Which description best matches this image? Estimate the quantities.\n"
        prompt += "\n".join(f"{n}. {menu[n]}" for n in sorted(menu))
        key = hashlib.sha256(f"{model}_{image_id}".encode()).hexdigest()[:16]
        rows.append(
            {
                "id": key,
                "model": model,
                "image_id": image_id,
                "question": prompt,
                "choices": sorted(menu),
                "family": family,
                "target": int(ratings[0]["gt_num"]),
                "image_path": f"images/{key}.png",
                "workers": [int(v["annot_id"]) for v in ratings],
                "answers": [int(v["answer_num"]) for v in ratings],
            }
        )
    rows.sort(key=lambda r: r["id"])
    with ThreadPoolExecutor(6) as t:
        rows = [r for r in t.map(download, rows) if r]
    with open("labels.jsonl", "w") as a, open("manifest.jsonl", "w") as b:
        for r in rows:
            a.write(json.dumps(r) + "\n")
            b.write(
                json.dumps(
                    {k: r[k] for k in ["id", "question", "image_path", "choices"]}
                )
                + "\n"
            )
    print(len(rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--fresh" in sys.argv, "--replica" in sys.argv)
