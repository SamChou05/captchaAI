"""Individual distractor masks, timestamps and donor/evaluation panels."""

import hashlib, json, re
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

RAW = Path("distractors_data/raw")
cv2.setNumThreads(1)
D = 96
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def records():
    files = list(RAW.glob("as_*.txt"))
    out = []
    audit = Counter()
    all_workers = set()
    debut = {}
    for file in sorted(files):
        text = file.read_text()
        uid = file.stem[3:]
        worker = re.search(r"\[workerId\] => (\w+)", text)
        photo = re.search(r"\[filenames\] => (.+)", text)
        rows = re.findall(r"Image (\w+): (2014-08-\d\d \d\d:\d\d:\d\d)", text)
        if not worker or not photo or not rows:
            audit["missing_fields"] += 1
            continue
        who = worker.group(1)
        all_workers.add(who)
        names = [Path(f).stem for f in photo[1].split(",")]
        stamps = [datetime.fromisoformat(x) for _, x in rows]
        ts = stamps[0]
        if who not in debut or ts < debut[who][0]:
            debut[who] = (ts, uid)
        if rows[-1][0] != "DONE":
            audit["unfinished"] += 1
            continue
        if (
            [n for n, v in rows] != list(map(str, range(11))) + ["DONE"]
            or names[0] != "instructions"
            or len(names) != 11
        ):
            audit["invalid_steps"] += 1
            continue
        audit["complete"] += 1
        wave = 1 if ts.day < 15 else 2
        for pos, name in enumerate(names[1:], 1):
            path = RAW / (uid + "__" + name + ".png")
            if not path.exists():
                audit["missing_mask"] += 1
                continue
            out.append(
                dict(
                    photo=name,
                    worker=who,
                    wave=wave,
                    assignment=uid,
                    seconds=int((stamps[pos + 1] - stamps[pos]).total_seconds()),
                    position=pos,
                    instruction_secs=int((stamps[1] - stamps[0]).total_seconds()),
                    timestamp=stamps[pos],
                    path=path,
                )
            )
    # Stable person-level pseudonyms for analysis.
    people = sorted(
        all_workers, key=lambda s: hashlib.sha256(("opaque-" + s).encode()).digest()
    )
    ix = {v: j for j, v in enumerate(people)}
    for row in out:
        row["first_assignment"] = debut[row["worker"]][1] == row["assignment"]
        row["worker"] = ix[row["worker"]]
    early = {r["worker"] for r in out if r["wave"] == 1}
    seen = set()
    rows = []
    for r in sorted(out, key=lambda r: r["timestamp"]):
        k = (r["wave"], r["worker"], r["photo"])
        if k in seen:
            audit["duplicate"] += 1
            continue
        seen.add(k)
        r["returning"] = r["wave"] == 2 and r["worker"] in early
        if r["returning"]:
            audit["repeat_across_waves"] += 1
        rows.append(r)
    return rows, dict(audit)


def parse(mask):
    red = mask[:, :, 2] > 0
    height, width = red.shape
    if not red.any():
        return dict(
            mask=np.zeros((D, D), bool),
            x=np.nan,
            y=np.nan,
            components=0,
            largest_share=0.0,
        )
    z = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Close two contacts of one component with a border, as in the original processor.
    for c in contours:
        p = c.reshape(-1, 2)
        for axis, end in [(0, width - 1), (1, height - 1)]:
            for edge in (0, end):
                r = p[p[:, axis] == edge]
                if len(r) >= 2:
                    cv2.line(z, tuple(r.min(0)), tuple(r.max(0)), 1, thickness=1)
    contours, _ = cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(z, contours, -1, 1, cv2.FILLED)
    areas = np.array([cv2.contourArea(c) + 1 for c in contours])
    primary = contours[int(areas.argmax())]
    # Use the deepest interior point of the dominant filled region as a one-tap proxy.
    x0, y0, w, h = cv2.boundingRect(primary)
    region = np.zeros((h + 2, w + 2), np.uint8)
    cv2.drawContours(region, [primary], -1, 1, cv2.FILLED, offset=(1 - x0, 1 - y0))
    dt = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    ys, xs = np.where(dt >= dt.max() - 0.001)
    j = ((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2).argmin()
    x = (x0 + xs[j] - 0.5) / width
    y = (y0 + ys[j] - 0.5) / height
    grid = cv2.resize(z * 255, (D, D), interpolation=cv2.INTER_AREA) >= 64
    grid[int(y * D), int(x * D)] = True
    return dict(
        mask=grid,
        x=x,
        y=y,
        components=len(contours),
        largest_share=float(areas.max() / areas.sum()),
    )


def compute(row):
    path = row["path"]
    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    # For metadata-only items only the presence of a red stroke is needed.
    if "id" in row:
        return parse(raw)
    return dict(components=int(raw[:, :, 2].any()))


def split(rows):
    workers = sorted({r["worker"] for r in rows if r["wave"] == 2})
    items = sorted({r["id"] for r in rows})
    mat = np.zeros((len(workers), len(items)))
    widx = {w: i for i, w in enumerate(workers)}
    iidx = {v: i for i, v in enumerate(items)}
    for r in rows:
        if r["wave"] == 2:
            mat[widx[r["worker"]], iidx[r["id"]]] += 1
    # Greedy coverage balancing with local improvements. Only assignments enter.
    choice = np.zeros(len(workers), int)
    total = np.zeros((3, len(items)))
    ix = np.argsort(-mat.sum(1))
    for j in ix:
        group = np.argmin(total @ mat[j])
        choice[j] = group
        total[group] += mat[j]
    rng = np.random.default_rng(911)
    for _ in range(10):
        for j in rng.permutation(ix):
            total[choice[j]] -= mat[j]
            group = np.argmin(total @ mat[j] + rng.random(3) * 0.01)
            total[group] += mat[j]
            choice[j] = group
    return dict(zip(workers, choice + 1)), total


def bundle(rows, keys):
    return {k: np.array([r[k] for r in rows]) for k in keys}


def main():
    rows, stats = records()
    print("records", len(rows), stats, flush=True)
    lookup = {v: k for k, v in json.load(open("map.json")).items()}
    subset = []
    extra = []
    for r in rows:
        if r["photo"] in lookup and not r["returning"]:
            r["id"] = lookup[r["photo"]]
            subset.append(r)
        else:
            extra.append(r)
    assignment, c = split(subset)
    print("panel counts", len(subset), [int(v) for v in c.min(1)], flush=True)
    for r in subset:
        r["panel"] = assignment[r["worker"]] if r["wave"] == 2 else 0
    keys = [
        "worker",
        "wave",
        "position",
        "seconds",
        "instruction_secs",
        "first_assignment",
    ]
    for part in [subset, extra]:
        with ThreadPoolExecutor(4) as pool:
            for r, attrs in zip(part, pool.map(compute, part)):
                r.update(attrs)
        if part is subset:
            np.savez_compressed(
                "marks.npz",
                **bundle(
                    subset,
                    keys
                    + ["id", "panel", "mask", "x", "y", "components", "largest_share"],
                ),
            )
            print("marks ready", flush=True)
    blank = defaultdict(bool)
    for r in rows:
        blank[r["assignment"]] |= r["components"] > 0
    for r in rows:
        r.update(
            empty=r["components"] == 0,
            empty_assignment=not blank[r["assignment"]],
            selected=r["photo"] in lookup,
        )
    np.savez_compressed(
        "timing.npz",
        **bundle(rows, keys + ["returning", "empty", "empty_assignment", "selected"]),
    )
    with open("audit.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
