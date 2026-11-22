import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    items = json.loads(Path("items.json").read_text())
    cases = [
        r["id"] for r in items if r["labels"][0]["usable"] != r["labels"][1]["usable"]
    ]
    assert len(cases) == 68
    rng = np.random.default_rng(15993)
    rng.shuffle(cases)
    source = {x["id"]: x for x in json.loads(Path("manifest.json").read_text())}
    mapping = {}
    for label, selected in [("one", cases[:38]), ("two", cases[30:])]:
        root = Path("blind") / label
        root.mkdir(parents=True, exist_ok=True)
        rng.shuffle(selected)
        entries = {}
        for i, code in enumerate(selected, 1):
            row = source[code]
            names = ["direct", "mark"]
            rng.shuffle(names)
            picture = Image.new("RGB", (1028, 920), (110, 110, 110))
            for j, k in enumerate(["reference"] + names):
                for column, p in enumerate(row[k]):
                    picture.paste(
                        Image.open(Path("tiles") / p), (516 * column, 308 * j)
                    )
            local = f"S{i:02}"
            picture.save(root / (local + ".png"))
            entries[local] = {"id": code, "order": names}
        (root / "INSTRUCTIONS.txt").write_text(
            """Inspect S01.png through S38.png using view_image, and only this folder. Each image has three rows and two columns. Every row shows one page BEFORE a click on the left and AFTER on the right. The first row is the requested interaction. The second and third are generated implementations A and B respectively. Which implementation better reproduces the intended interaction function? Judge the specific effect and the affected control, ignoring unrelated visual styling. Record A, B or T (tie) as your first response. Also record A or B as your best forced choice, using the same choice if your first response was decisive. Save headerless CSV rows S01,A,A or S01,T,B through S38 in answers.csv. Do not inspect any keys or other directories. Please state your model version if known. No git or outreach.\n"""
        )
        mapping[label] = entries
    Path("mapping.json").write_text(json.dumps(mapping))


if __name__ == "__main__":
    main()
