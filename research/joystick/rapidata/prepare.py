"""Fetch the pinned Rapidata subset into the current external working directory."""

import hashlib
import json
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests

REVISION = "b66c95ebba65f1ac0f12b3e071d74184b7283eed"
DATASET = "Rapidata/image-to-video-camera-movement-human-feedback-benchmark"
HOST = "https://huggingface.co"
BASE = f"{HOST}/datasets/{DATASET}/resolve/{REVISION}"
ROOT = Path.cwd()
ORIG = ROOT / "originals"
CLIPS = ROOT / "clips"
RANKING = ROOT / "ranking"
ORIGINAL_DIGEST = "b8a02041c43f5f6c452b290aa6cef5765fab5650ce38a066908a25aae52498e5"
MODELS = ("Yume 1.5", "Sana WM")
MOTION_TAGS = {
    "Move forward",
    "Move back",
    "Move left",
    "Move right",
    "Tilt up",
    "Tilt down",
    "Turn left",
    "Turn right",
    "1 motion",
}


MOTIONS = {
    "The camera moves straight forward into the scene, holding its direction of view fixed.": "forward",
    "The camera retreats straight backward, holding its direction of view fixed.": "backward",
    "The camera slides straight to the left, holding its direction of view fixed.": "left",
    "The camera slides straight to the right, holding its direction of view fixed.": "right",
    "The camera tilts thirty degrees downward, staying in place.": "tilt_down",
    "The camera tilts thirty degrees upward, staying in place.": "tilt_up",
    "The camera turns forty-five degrees to the right, staying in place.": "turn_right",
    "The camera turns ninety degrees to the left, staying in place.": "turn_left",
}

CANDIDATES = [
    "Yume 1.5",
    "Sana WM",
    "Alaya World",
    "Dream X World",
    "Cosmos 3 Nano",
    "Atlas",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def media_id(url):
    return "r" + hashlib.sha256(url.encode()).hexdigest()[:12]


def download(job):
    url, dest, expected = job
    if dest.is_file() and (expected is None or sha(dest) == expected):
        return
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            if expected:
                assert hashlib.sha256(r.content).hexdigest() == expected
            else:
                assert b"ftyp" in r.content[:40]
            temp = dest.with_suffix(".part")
            temp.write_bytes(r.content)
            temp.replace(dest)
            return
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1)


def pool(func, jobs):
    with ThreadPoolExecutor(max_workers=5) as ex:
        return list(ex.map(func, jobs))


def read_sources():
    listing = requests.get(
        f"{HOST}/api/datasets/{DATASET}/tree/{REVISION}/data", timeout=30
    )
    listing.raise_for_status()
    shards = listing.json()
    assert len(shards) == 165
    pool(
        download,
        [(f"{BASE}/{r['path']}", ROOT / r["path"], r["lfs"]["oid"]) for r in shards],
    )
    rows = []
    actions = defaultdict(set)
    for p in sorted(v["path"] for v in shards):
        for i, row in enumerate(pq.read_table(p).to_pylist()):
            if row["prompt"] in MOTIONS:
                row["source_row"] = [p, i]
                rows.append(row)
                actions[row["input_image"]].add(row["prompt"])
    return rows, {im for im, v in actions.items() if len(v) == 8}


def assemble(rows, balanced):
    pairs = []
    study = {}
    pilot = {}
    for row in rows:
        rated = row["model1"] in CANDIDATES and row["model2"] in CANDIDATES
        tag = set(row["prompt_tags"]) - MOTION_TAGS
        assert len(tag) == 1
        common = {
            "scene": tag.pop(),
            "source_still": row["input_image"],
            "action": MOTIONS[row["prompt"]],
        }
        rec = dict(**common, source_row=row["source_row"])
        for side in (1, 2):
            url = row[f"video{side}"]
            key = media_id(url)
            model = row[f"model{side}"]
            info = dict(
                id=key,
                model=model,
                path=str(ORIG / (key + ".mp4")),
                url=url,
                prompt=row["prompt"],
                reference_gif=row["reference_gif"],
                **common,
            )
            if rated:
                study[key] = info
            if model in MODELS and row["input_image"] in balanced and key not in pilot:
                pilot[key] = dict(**info, source_row=row["source_row"], side=side)
            rec[f"id{side}"] = key
            rec[f"model{side}"] = model
        if rated:
            votes = json.loads(row["detailed_results_movement"])
            rec["votes"] = "".join(x["votedFor"] for x in votes)
            rec["vote_dates"] = [x["votedAt"] for x in votes]
            pairs.append(rec)
    assert (len(study), len(pilot), len(pairs)) == (945, 208, 1812)
    return pairs, study, pilot


def meta(path):
    res = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(res)["streams"][0]


def render(dst):
    src = ORIG / (dst["id"] + ".mp4")
    info = meta(src)
    dst["original"] = str(src)
    dst["original_video"] = info
    dst["source_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    target = CLIPS / src.name
    dst["path"] = str(target)
    dst["kind"] = "generated"
    if not target.exists():
        tmp = target.with_suffix(".part.mp4")
        vf = "fps=16,scale=384:216:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,pad=384:216:(ow-iw)/2:(oh-ih)/2,setsar=1"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-threads",
                "1",
                "-i",
                str(src),
                "-an",
                "-map_metadata",
                "-1",
                "-t",
                "2",
                "-filter_threads",
                "1",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "1",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(target)
    info = meta(target)
    assert (info["width"], info["height"], info["r_frame_rate"], info["nb_frames"]) == (
        384,
        216,
        "16/1",
        "32",
    ), info
    dst["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    return dst


def main():
    for folder in [ORIG, CLIPS, RANKING, ROOT / "data"]:
        folder.mkdir(exist_ok=True)
    pairs, study, pilot = assemble(*read_sources())
    videos = study | pilot
    pool(
        download, [(item["url"], Path(item["path"]), None) for item in videos.values()]
    )
    hashes = {key: sha(Path(item["path"])) for key, item in videos.items()}
    digest = hashlib.sha256(
        "\n".join(f"{k} {hashes[k]}" for k in sorted(hashes)).encode()
    ).hexdigest()
    assert digest == ORIGINAL_DIGEST, "Video assets changed upstream."
    for key, item in study.items():
        item["sha256"] = hashes[key]
    dump(RANKING / "pairs.json", pairs)
    dump(RANKING / "clips.json", list(study.values()))
    pilot_rows = pool(render, [pilot[k] for k in sorted(pilot)])
    dump(ROOT / "provenance.json", pilot_rows)
    manifest = [
        {k: r[k] for k in ("id", "path", "action", "scene", "kind")} for r in pilot_rows
    ]
    dump(ROOT / "manifest.json", manifest)


if __name__ == "__main__":
    main()
