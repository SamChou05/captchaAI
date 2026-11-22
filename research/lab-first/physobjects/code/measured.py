import itertools
import json
import re
from pathlib import Path

import numpy as np
from measured_load import read
from PIL import Image

EXCLUDE = {
    "gardening_shears",
    "lighter",
    "hammer",
    "drill",
    "screwdriver",
    "kitchen_knife",
    "safety_razer",
    "pliers",
    "swiss_army_knife",
}
RENAMES = {
    "ollie_the_monkey": "Toy",
    "red_lego_brick": "Toy brick",
    "green_lego_brick": "Toy brick",
    "little_stapler": "Stapler",
    "big_stapler": "Stapler",
    "dali_clock": "Clock",
    "airplane_clock": "Clock",
    "tv_remote": "Remote control",
    "mouse": "Computer mouse",
    "small_elephant": "Toy",
    "big_elephant": "Toy",
    "marshy_the_elephant": "Toy",
    "big_bowl": "Bowl",
    "small_bowl": "Bowl",
    "15_puzzle": "Puzzle",
    "sun_chips": "Snack",
    "boy_doll": "Doll",
    "ivans_phone": "Mobile phone",
    "keyboard": "Computer keyboard",
    "presentaiton_remote": "Remote control",
    "view_master": "Toy viewer",
    "wooden_train_track": "Toy train track",
    "wooden_spoon": "Spoon",
}


def prepare():
    _, items = read()
    root = Path("measured")
    imgs = root / "images"
    imgs.mkdir(parents=True, exist_ok=True)
    estimates = {}
    for s in Path("predictions.txt").read_text().splitlines():
        m = re.match(
            r"test_set_images/(\S+\.jpg) probably weighs about ([\d.]+) pounds\.", s
        )
        if m:
            estimates[m[1]] = float(m[2])
    valid = {}
    masses = {}
    expert = {}
    for key, all_views in sorted(items.items()):
        if key in EXCLUDE:
            continue
        item, name = min(all_views, key=lambda p: p[1])
        mass = item[-1]
        k = len(valid)
        label = RENAMES.get(key, key.replace("_", " ").capitalize())
        mass = round(float(mass), 3)
        assert all(abs(float(v[0][-1]) - mass) <= 0.00051 for v in all_views)
        img = item[0]
        # Isolated object on a white background, shown as a single box.
        Image.fromarray(img).save(imgs / f"{k}.png")
        valid[k] = {
            "file": f"{k}.png",
            "box": [1, 1, 296, 296],
            "size": [299, 299],
            "cat": label,
            "instance": key,
        }
        masses[k] = mass
        expert[k] = estimates[Path(name).name]
    rng = np.random.default_rng(77230)
    pool = list(itertools.combinations(valid, 2))
    rng.shuffle(pool)
    labels = []
    test = {}
    for a, b in pool:
        if masses[a] == masses[b]:
            continue
        if rng.choice([False, True]):
            a, b = b, a
        g = int(masses[b] > masses[a])
        m = max(masses[a], masses[b]) / min(masses[a], masses[b])
        j = len(labels) + 1
        labels.append(
            {
                "concept": "mass",
                "split": "test",
                "ids": [a, b],
                "same": valid[a]["cat"] == valid[b]["cat"],
                "case": j,
            }
        )
        test[j] = {"answer": g, "ratio": m, "original": int(expert[b] > expert[a])}
        if j == 96:
            break
    (root / "labels.json").write_text(json.dumps(labels))
    (root / "outcomes.json").write_text(json.dumps(test))
    (root / "images.json").write_text(json.dumps(valid))
    print(len(valid))


if __name__ == "__main__":
    prepare()
