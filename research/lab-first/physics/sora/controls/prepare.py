"""Prepare blinded reader and model inputs spanning a full clip or its first second."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MEDIA = Path(
    os.environ.get("SORA_MEDIA", "/private/tmp/lab-first/sora-ratings")
).resolve()
ROOT = Path(os.environ.get("SORA_CONTROLS", str(MEDIA / "controls"))).resolve()
QUESTION = "Does gravity, movements, collisions, and interactions make physical sense in this video?"
OPTIONS = "5 Make total sense, 4 Mostly make sense, 3 Somewhat make sense, 2 Rarely make sense, 1 Don't make any sense."
ARMS = ("full", "short")
SIZE = (288, 160)
EXCLUDED = {"147", "150"}


def manifest():
    # Source prompt, file URL and any other fields have no role in judging.
    rows = []
    for line in (MEDIA / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["id"] in EXCLUDED:
            continue
        item = {k: row[k] for k in ("id", "path", "bytes", "sha256")}
        assert item["path"] == f"videos/{item['id']}.mp4"
        rows.append(item)
    assert len(rows) == len({v["id"] for v in rows}) == 180
    return rows


def order(rows, arm):
    # Preserve the two blank slots in the order assigned to the original readers.
    ids = {r["id"] for r in rows} | EXCLUDED
    return sorted(
        ids, key=lambda k: hashlib.sha256(f"sora-7701-{arm}-{k}".encode()).digest()
    )


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def convert(row):
    import av

    path = MEDIA / row["path"]
    assert path.stat().st_size == row["bytes"]
    with path.open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == row["sha256"], path
    dst = ROOT / "frames" / (row["id"] + ".npz")
    if dst.exists():
        with np.load(dst) as s:
            t = json.loads(s["info"].item())
            assert t["sha256"] == row["sha256"]
            return t
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        stream.thread_count = 1
        n = stream.frames
        fps = float(stream.average_rate)
        width, height = stream.width, stream.height
        assert n > 0 and abs(width / height - 16 / 9) < 0.03
        indices = {
            "full": np.rint(np.linspace(0, n - 1, 17)).astype(int).tolist(),
            "short": np.rint(np.linspace(0, min(n, int(np.ceil(fps))) - 1, 17))
            .astype(int)
            .tolist(),
        }
        take = set(indices["full"] + indices["short"])
        chosen = {}
        pts = []
        for j, frame in enumerate(f.decode(stream)):
            pts.append(float(frame.time))
            if j in take:
                chosen[j] = np.asarray(
                    frame.to_image().resize(SIZE, Image.Resampling.BICUBIC)
                )
        assert len(pts) == n and np.allclose(np.array(pts) - pts[0], np.arange(n) / fps)
    info = {
        "id": row["id"],
        "sha256": row["sha256"],
        "frames": n,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": n / fps,
        "indices": indices,
    }
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        info=json.dumps(info),
        **{arm: np.stack([chosen[i] for i in indices[arm]]) for arm in ARMS},
    )
    tmp.replace(dst)
    return info


def packet(rows, arm):
    key = {f"C{j:03d}": uid for j, uid in enumerate(order(rows, arm), 1)}
    outdir = ROOT / ("packet_" + arm)
    outdir.mkdir(exist_ok=True)
    key_file = ROOT / ("key_" + arm + ".json")
    if key_file.exists():
        assert json.loads(key_file.read_text()) == key
    instructions = f"""Each row has one ID and nine images extracted at equal intervals from one video sample, left to right in time. Each row is independent. Rate physical realism, using just the shown frames, with this question.

{QUESTION}
{OPTIONS}

Inspect only sheet01.jpg through sheet46.jpg, using view_image on each whole sheet in order. Each has four rows except the last with two. Choose one integer from 1 to 5 per row, including when uncertain. Omit rows marked PENDING until their frames arrive. Write answers.csv in this directory with up to 182 headerless rows C001,4 through C182,3 (numbers are format examples). Verify order and count. Do not consult other files, sources or agents or use image processing. Report what context you saw and model identity if known.
"""
    atomic(outdir / "instructions.txt", instructions)
    entries = list(key.items())
    completed = 0
    w, h = 160, 90
    for i in range(0, len(entries), 4):
        group = entries[i : i + 4]
        target = outdir / f"sheet{i // 4 + 1:02d}.jpg"
        im = Image.new("RGB", (w * 9, (h + 22) * len(group)), "white")
        draw = ImageDraw.Draw(im)
        for j, (label, uid) in enumerate(group):
            yy = (h + 22) * j
            draw.text((2, yy), label, fill="black", font_size=16)
            if uid in EXCLUDED:
                draw.text(
                    (25, yy + 40),
                    "PENDING — Skip this row until the clip arrives",
                    fill="black",
                    font_size=16,
                )
                continue
            with np.load(ROOT / "frames" / (uid + ".npz")) as data:
                for k, pix in enumerate(data[arm][::2]):
                    thumb = Image.fromarray(pix).resize(
                        (w, h), Image.Resampling.LANCZOS
                    )
                    im.paste(thumb, (k * w, yy + 22))
        tmp = target.with_suffix(".tmp.jpg")
        im.save(tmp, quality=93)
        tmp.replace(target)
        completed += 1
    atomic(key_file, json.dumps(key, indent=2))
    return completed


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "frames").mkdir(exist_ok=True)
    data = manifest()
    with ThreadPoolExecutor(3) as pool:
        items = list(pool.map(convert, data))
    print(
        "clips",
        len(items),
        "full/short sheets",
        *(packet(data, s) for s in ARMS),
        flush=True,
    )
    atomic(ROOT / "timings.jsonl", "".join(json.dumps(k) + "\n" for k in items))
    atomic(
        ROOT / "probe_videos.json",
        json.dumps({r["id"]: str(MEDIA / r["path"]) for r in data}),
    )


if __name__ == "__main__":
    main()
