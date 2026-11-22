"""Pick click transitions using archive membership, holding judgment values aside."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from archive import CACHE, directory, fetch


def host(url):
    name = urlsplit(url).hostname
    if name is None:
        raise ValueError(url)
    parts = name.split(".")
    suffix = ".".join(parts[-2:])
    if suffix in ["co.uk", "com.au", "com.cn", "co.jp"]:
        return ".".join(parts[-3:])
    return suffix


def candidates():
    index = directory()
    paths = defaultdict(list)
    for name in index:
        paths[str(Path(name).parent)].append(name)
    result = []
    for page in range(1, 128):
        info = json.loads((CACHE / f"{page}/action.json").read_text())
        for k, v in info.items():
            if not k.isdigit():
                continue
            row = {
                "page": page,
                "action": int(k),
                "site": host(info["link"]),
                "id": f"{page}:{k}",
            }
            row["reference"] = [f"{page}/{v[a]}.png" for a in ["src", "dst"]]
            if not all(p in index for p in row["reference"]):
                continue
            for method in ["direct", "mark"]:
                root = f"{page}/result/{k}-{method}_prompt-gemini"
                after = [x for x in paths[root] if x.endswith("_click.png")]
                before = root + "/0_source.png"
                if before in index and len(after) == 1:
                    row[method] = [before, after[0]]
            if "direct" in row and "mark" in row:
                result.append(row)
    return result


def main():
    pool = candidates()
    print("pool", len(pool), len({r["site"] for r in pool}), flush=True)
    # Up to two transition IDs per registrable site, independent of labels.
    sites = defaultdict(list)
    for row in pool:
        sites[row["site"]].append(row)
    rows = []
    key = lambda r: sha256(("gws-1:" + r["id"]).encode()).digest()
    for group in sites.values():
        rows.extend(sorted(group, key=key)[:2])
    rows.sort(key=key)
    Path("manifest.json").write_text(json.dumps(rows))
    names = [
        p for r in rows for name in ["reference", "direct", "mark"] for p in r[name]
    ]
    names.extend(
        r[k][0].rsplit("/", 1)[0] + ".html" for r in rows for k in ["direct", "mark"]
    )
    fetch(names)


if __name__ == "__main__":
    main()
