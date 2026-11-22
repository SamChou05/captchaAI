"""Read FUTO swipe-5 for a session- and word-separated adaptation study."""

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("ds/swipe-5")
PAIRS = {"german": "de", "azerty": "fr", "spanish": "es", "qwerty": "en"}


def keyboard(layout):
    d = json.loads((ROOT / "layouts" / f"{layout}.json").read_text())
    return {v["letter"]: (v["cx"], v["cy"]) for v in d["keys"]}


def normalize(word, keys):
    letters = []
    for c in word.lower().replace("’", "'").replace("ß", "ss").replace("œ", "oe"):
        if c in keys:
            letters.append(c)
        elif c.isalpha():
            ch = unicodedata.normalize("NFD", c)[0]
            if ch not in keys:
                return ""
            letters.append(ch)
        elif c.isdigit():
            return ""
    return "".join(letters).strip("'")


def bucket(text):
    return int.from_bytes(
        hashlib.sha256(("76054:" + text).encode()).digest()[:4], "big"
    )


def resample(points):
    data = np.array([[p["x"], p["y"], p["t"]] for p in points])
    x, y, t = data.T
    t = t - t[0]
    if (
        t[-1] <= 0
        or t[-1] > 30000
        or np.any(np.diff(t) < 0)
        or not np.isfinite(data).all()
    ):
        return None
    time = np.linspace(0.0, t[-1], max(2, round(t[-1] * 0.06) + 1))
    fixed = np.linspace(0, len(time) - 1, 64)
    xy = np.stack(
        [np.interp(fixed, np.arange(len(time)), np.interp(time, t, c)) for c in [x, y]]
    )
    return xy.astype("float32"), int(t[-1])


def read(out=Path("features")):
    layouts = {name: keyboard(name) for name in PAIRS}
    allrows = defaultdict(list)
    stats = {name: Counter() for name in PAIRS}
    first = {}
    sessions = defaultdict(set)
    for line in (ROOT / "swipe5.jsonl").open():
        r = json.loads(line)
        layout = r["layout"]
        sid = r["session"]
        first[sid] = min(first.get(sid, float("inf")), r["id"])
        if PAIRS.get(layout) != r["language"]:
            continue
        sessions[layout].add(sid)
        ct = stats[layout]
        ct["all"] += 1
        if r["dual_finger"] or not isinstance(r["data"], list):
            continue
        ct["single_finger"] += 1
        word = normalize(r["word"], layouts[layout])
        if not 3 <= len(word) <= 16:
            continue
        ct["word_eligible"] += 1
        if len(r["data"]) < 2:
            continue
        a = resample(r["data"])
        if a is None:
            continue
        ct["eligible"] += 1
        xy, ms = a
        allrows[layout].append(
            {
                "id": r["id"],
                "session": sid,
                "canvas": str((round(r["canvas_width"]), round(r["canvas_height"]))),
                "word": word,
                "ms": ms,
                "xy": xy,
            }
        )
    reserved = set.union(*(v for k, v in sessions.items() if k != "qwerty"))

    out.mkdir(exist_ok=True)
    for layout, rows in allrows.items():
        stored = []
        points = []
        for r in rows:
            sid = r["session"]
            if layout == "qwerty" and sid in reserved:
                continue
            r["first"] = first[sid] == r["id"]
            r["test_user"] = bucket("user:" + sid) % 2 == 0
            r["test_word"] = bucket("word:" + r["word"]) % 2 == 0
            r["session"] = hashlib.sha256(sid.encode()).hexdigest()
            points.append(r.pop("xy"))
            stored.append(r)
        np.savez_compressed(
            out / f"{layout}_data.npz", xy=np.array(points), items=json.dumps(stored)
        )
        ct = stats[layout]
        ct["total_sessions"] = len(sessions[layout])
        ct["kept"] = len(stored)
        ct["unique_words"] = len({r["word"] for r in stored})
        ct["median_ms"] = float(np.median([r["ms"] for r in stored]))
        ct["n_first"] = sum(row["first"] for row in stored)
        for bit, label in [(False, "train"), (True, "test")]:
            subset = [
                r for r in stored if r["test_user"] == bit and r["test_word"] == bit
            ]
            ct[label + "_rows"] = len(subset)
            ct[label + "_sessions"] = len({r["session"] for r in subset})
            ct[label + "_words"] = len({r["word"] for r in subset})
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    read()
