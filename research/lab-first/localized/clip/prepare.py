"""Select a single manual terminal box, then obtain its authentic public clip."""

from pathlib import Path
import concurrent.futures, hashlib, json, subprocess
from collections import Counter
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parent
W = ROOT / ".work"
DATA = ROOT / "data"
URL = "https://ai-generated-videos-icl.s3.us-east-1.amazonaws.com/"
ANN = "https://geneva-annotations.s3.us-east-1.amazonaws.com/AnnotatedVideos.json"
ANN_SHA = "3a69cb40ee35ae1e035946babded04c6ce2e4f2e967be65cd032c9cea0531160"


def digest(x):
    return hashlib.sha256(("geneva-short-v1|" + x).encode()).hexdigest()


def download(url, path):
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "90", url, "-o", str(tmp)],
            check=True,
        )
        tmp.rename(path)


def select():
    download(ANN, W / "geneva.json")
    with (W / "geneva.json").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == ANN_SHA
    candidates = []
    for r in json.load(open(W / "geneva.json")):
        name = r["videoID"].strip('"')
        gen = name.split("/")[0]
        if gen not in {"sora", "vc2"}:
            continue
        end = {"sora": 5.0, "vc2": 1.6}[gen]
        manual = [
            b
            for b in json.loads(r.get("annotation") or "[]")
            if not b.get("interpolated", False)
        ]
        labels = json.loads(r.get("labels") or "[]")
        if len(manual) != 1 or len(labels) != 1 or manual[0]["time"] != end:
            continue
        b = manual[0]
        width, height = float(r["videoWidth"]), float(r["videoHeight"])
        box = np.array([b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]) / [
            width,
            height,
            width,
            height,
        ]
        if np.any(box < -0.01) or np.any(box > 1.01) or np.any(box[2:] <= box[:2]):
            continue
        worker = digest(r["userID"].split("_")[0])
        train = int(worker, 16) % 5 < 3
        split = ("train" if train else "same") if gen == "vc2" else "transfer"
        if gen == "sora" and train:
            continue
        categories = set(labels[0].get("categories", []))
        visual = bool(
            categories
            & {"Visual Artifacts", "Shape, Form, Geometry", "Motion", "Physics"}
        )
        candidates.append(
            dict(
                id=digest(name)[:16],
                split=split,
                source=name,
                worker=worker,
                width=int(width),
                height=int(height),
                end=end,
                visual=visual,
                box=box.clip(0, 1).tolist(),
            )
        )
    print("available", Counter(v["split"] for v in candidates), flush=True)
    seen = set()
    out = []
    workers = {}
    for split, n in [("train", 256), ("same", 128), ("transfer", 128)]:
        group = [
            v
            for v in candidates
            if v["split"] == split and Path(v["source"]).stem not in seen
        ]
        group = sorted(group, key=lambda v: v["id"])[:n]
        assert len(group) == n and len({r["id"] for r in group}) == n
        for v in group:
            v["worker"] = workers.setdefault(v["worker"], len(workers))
            seen.add(Path(v["source"]).stem)
        out.extend(group)
    return out


def process(item):
    id = item["id"]
    src = W / "videos" / (id + ".mp4")
    download(URL + item["source"], src)
    item["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    if (W / "final" / (id + ".jpg")).exists():
        return item
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,duration,nb_frames",
                "-of",
                "json",
                str(src),
            ]
        )
    )["streams"][0]
    assert abs(float(meta["duration"]) - item["end"]) < 0.05, meta
    assert (int(meta["width"]), int(meta["height"])) == (item["width"], item["height"])
    total = int(meta["nb_frames"])
    start = total - round(total * 1.6 / item["end"])
    # Eight full frames at evenly spaced indices, including the final displayed frame.
    frame_ids = np.linspace(start, total - 1, 8).round().astype(int)
    select = "select='" + "+".join(f"eq(n,{n})" for n in frame_ids) + "'"
    width = 448
    height = round(item["height"] * width / item["width"] / 2) * 2
    filt = select + f",scale={width}:{height}:flags=bicubic"
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            str(src),
            "-vf",
            filt,
            "-vsync",
            "0",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-an",
            "-",
        ]
    )
    frames = np.frombuffer(raw, "u1").reshape(8, height, width, 3)
    folder = W / "frames" / id
    folder.mkdir(exist_ok=True)
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(folder / f"{i}.jpg", quality=95)
    (W / "final" / (id + ".jpg")).write_bytes((folder / "7.jpg").read_bytes())
    return item


def main():
    for p in (W, DATA, W / "videos", W / "frames", W / "final"):
        p.mkdir(exist_ok=True)
    sel = select()
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        items = list(ex.map(process, sel))
    assert len({r["sha256"] for r in items}) == len(items)
    assert len({Path(r["source"]).stem for r in items}) == 512
    ids = [r["id"] for r in items]
    (W / "ids.json").write_text(json.dumps(ids))
    (W / "items.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in items)
    )
    for r in items:
        x1, y1, x2, y2 = r.pop("box")
        r["small"] = (x2 - x1) * (y2 - y1) <= 0.25
    encoded = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in items)
    manifest = DATA / "manifest.jsonl"
    if manifest.exists():
        assert manifest.read_text() == encoded, (
            "Study selection or video hashes changed"
        )
    manifest.write_text(encoded)
    print("verified", len(items))


if __name__ == "__main__":
    main()
