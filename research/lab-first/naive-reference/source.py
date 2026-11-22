"""Join the Stanford one-click calibration trials and create a target-blind packet."""

import ast
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

S = "ABCDEFGHIJKL"
SOURCE = Path("sources")


def h(v):
    return hashlib.sha256(("naive/v1/" + v).encode()).hexdigest()


def get(path):
    with ZipFile(SOURCE / "tg.zip") as z:
        return z.read(z.namelist()[0] + path)


def read(stem):
    csv.field_size_limit(3000000)
    return list(csv.DictReader(io.StringIO(get("data/" + stem + ".csv").decode())))


def unpack(s):
    try:
        return json.loads(s)
    except ValueError:
        return ast.literal_eval(s)


def write(f, rows):
    Path(f).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def main():
    ids = {}
    per = defaultdict(int)
    seen = defaultdict(set)
    for r in read("tgmatchercalibration-trials"):
        if r["type"] != "selection":
            continue
        wid = r["workerid"]
        per[wid] += 1
        target = r["correct_tangram"]
        first = target not in seen[wid]
        seen[wid].add(target)
        v = unpack(r["text"])
        if len(v) != 1:
            continue
        assert v[0]["role"] == "speaker"
        text = v[0]["text"]
        key = h(text)[:12]
        item = ids.setdefault(
            key, dict(id=key, text=text, target=target, game=r["gameId"], votes=[])
        )
        assert item["target"] == target
        item["votes"].append(
            dict(
                person=wid,
                order=per[wid],
                first=first,
                response=r["selected"],
                rt=int(r["button_rt"]),
            )
        )
    assert len(ids) == 134
    items = sorted(ids.values(), key=lambda x: x["id"])
    write("packet.jsonl", [dict(id=r["id"], text=r["text"]) for r in items])
    write("calibration.jsonl", items)
    with ZipFile(SOURCE / "banana_repo.zip") as z:
        Path("board.png").write_bytes(
            z.read(z.namelist()[0] + "data/compiled_grid.png")
        )


if __name__ == "__main__":
    main()
