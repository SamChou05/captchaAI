"""Select independently rated outputs of two additional generator families."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sample

FAMILIES = {
    "ltx": ["ltx-2-19b-dev", "ltx-2.3-22b-dev"],
    "cosmos": ["cosmos-predict2.5-2b", "cosmos-predict2.5-14b"],
}


def cohort(root):
    rows = []
    for family, (earlier, later) in FAMILIES.items():
        sample.MODELS = {family + "a": earlier, family + "b": later}
        data = sample.read(root)
        for a, b in zip(data[::2], data[1::2]):
            if len(set(a["votes"]) | set(b["votes"])) < 4:
                continue
            if family == "ltx":
                for item in (a, b):
                    item["local"] = item["local"].replace("-dev/", "-dev-one-stage/")
            a["family"] = family
            b["family"] = family
            rows.extend([a, b])
    assert len(rows) == 400
    return rows


if __name__ == "__main__":
    src = Path(sys.argv[1])
    rows = cohort(src)
    sample.src = src
    Path("initial.json").write_text(json.dumps(rows))
    with ThreadPoolExecutor(max_workers=10) as pool:
        data = list(pool.map(sample.obtain, rows))
    Path("manifest.json").write_text(json.dumps(data))
