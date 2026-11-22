"""Render two disjoint blinded packets, one clip per test pair per reader."""

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

W, H = 160, 128
HEADER = 31
CACHE = Path(".strips")
INSTRUCTIONS = """Each row has an ID, a physical rule stated in words, and nine still frames from one generated video, ordered from first to last. Assess only that row's statement against what you can see. Is the rule followed in the video, violated, or impossible to determine? Answer Y for followed, N for violated, ? for cannot determine. A missing required object or an event you cannot judge can make a statement indeterminate. Judge the displayed video itself rather than the plausibility of the statement in general. The statements are independent.

AFTER the rule answer, give an overall physical commonsense rating for that video. How likely is the entire depicted event to obey the physical laws of the real world? Consider the whole sequence and any other visible physical defects beyond the listed rule. Use 1 = very unlikely, 2 = unlikely, 3 = neutral, 4 = likely, 5 = very likely. Always give a rating, including when the particular rule cannot be determined.

Read sheet01.jpg through sheet40.jpg with view_image, as entire sheets, in order. Each contains four independent rows. Save answers.csv here as 160 headerless rows, e.g. R001,Y,4, one printed ID, rule judgment and overall rating per line in ascending ID order. Verify format and count. Use only these instructions and the complete images in your packet. Do not inspect any other files or use image processing, external sources, other readers or prior information. Report the count, model identity if given, surrounding context and any deviations. This is an authorized scientific judgment task.
"""


def key(prefix, r):
    return hashlib.sha256((prefix + "-" + r["id"]).encode()).digest()


def assign(rows):
    parts = [[], []]
    train = [r for r in rows if r["split"] == "train"]
    test = defaultdict(list)
    for r in rows:
        if r["split"] == "test":
            test[r["pair"]].append(r)
    for j, r in enumerate(sorted(train, key=lambda r: key("allocation-83", r))):
        parts[j % 2].append(r)
    for options in test.values():
        assert len(options) == 2
        for j, r in enumerate(sorted(options, key=lambda r: key("allocation-83", r))):
            parts[j].append(r)
    return [sorted(v, key=lambda r: key("order-1000", r)) for v in parts]


def strip(row):
    path = Path(row["path"])
    out = CACHE / (row["id"] + ".png")
    meta = out.with_suffix(".json")
    if out.exists() and meta.exists():
        return
    with av.open(str(path)) as video:
        st = video.streams.video[0]
        st.thread_count = 1
        count = int(st.frames)
        rate = float(st.average_rate)
        if count < 1:
            with av.open(str(path)) as counter:
                counter.streams.video[0].thread_count = 1
                count = sum(1 for _ in counter.decode(video=0))
        ids = np.rint(np.linspace(0, count - 1, 9)).astype(int)
        assert len(set(ids)) == 9
        which = {frame_no: i for i, frame_no in enumerate(ids)}
        ribbon = Image.new("RGB", (W * 9, H), (32, 33, 35))
        dates = []
        for j, f in enumerate(video.decode(st)):
            if j not in which:
                continue
            im = ImageOps.contain(f.to_image(), (W - 1, H), Image.Resampling.LANCZOS)
            ribbon.paste(im, (which[j] * W + (W - im.width) // 2, (H - im.height) // 2))
            dates.append(float(f.time))
        assert j == count - 1 and len(dates) == 9 and np.all(np.diff(dates) > 0)
        meta.write_text(
            json.dumps(
                dict(
                    width=st.width,
                    height=st.height,
                    frames=count,
                    fps=rate,
                    duration=count / rate,
                    selected=ids.tolist(),
                    timestamps=dates,
                )
            )
        )
        ribbon.save(out, compress_level=1)


def make(index, items):
    assert len(items) == 160
    target = Path("packets") / ("reader" + str(index))
    temp = target.with_suffix(".tmp")
    temp.mkdir(parents=True, exist_ok=True)
    mapping = {}
    hashes = {}
    font = ImageFont.load_default(size=20)
    for start in range(0, len(items), 4):
        sheet = Image.new("RGB", (W * 9, (H + HEADER) * 4), "white")
        draw = ImageDraw.Draw(sheet)
        for j, rec in enumerate(items[start : start + 4]):
            uid = f"R{start + j + 1:03d}"
            mapping[uid] = rec["id"]
            y = j * (H + HEADER)
            text = f"{uid}    {rec['rule']}"
            assert draw.textlength(text, font=font) < sheet.width - 6
            draw.text((6, y + 3), text, fill=(20, 20, 20), font=font)
            with Image.open(CACHE / (rec["id"] + ".png")) as row:
                sheet.paste(row, (0, y + HEADER))
        dst = temp / f"sheet{start // 4 + 1:02}.jpg"
        sheet.save(dst, quality=94, subsampling=0)
        hashes[dst.name] = hashlib.sha256(dst.read_bytes()).hexdigest()
    (temp / "instructions.txt").write_text(INSTRUCTIONS)
    if target.exists():
        for cand in temp.iterdir():
            assert (target / cand.name).read_bytes() == cand.read_bytes()
            cand.unlink()
        temp.rmdir()
    else:
        temp.rename(target)
    return mapping, hashes


def main():
    rows = list(map(json.loads, open("blind_manifest.jsonl")))
    CACHE.mkdir(exist_ok=True)
    ready = [r for r in rows if Path(r["path"]).exists()]
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(strip, ready))
    print(len(ready), "strips", flush=True)
    if len(ready) != len(rows):
        return
    sources = {}
    checksums = {}
    for j, items in enumerate(assign(rows), 1):
        p = f"reader{j}"
        sources[p], checksums[p] = make(j, items)
    data = {
        r["id"]: json.loads((CACHE / (r["id"] + ".json")).read_text()) for r in rows
    }
    for name, values in [
        ("reader_map", sources),
        ("packet_sha256", checksums),
        ("video_info", data),
    ]:
        Path(name + ".json").write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    main()
