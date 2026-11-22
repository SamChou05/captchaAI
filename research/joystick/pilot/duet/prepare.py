"""Rebuild the frozen two-clip pilot from the pinned WorldReward-Bench cache."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from worldreward import COMMANDS, REV

# Two matched scenes and a fresh scene per command. Selection is described in ASSETS.md.
PACKET = [
    ("left", 19, "wrb_0359", "wrb_0654", "wrb_0536"),
    ("right", 7, "wrb_0094", "wrb_0191", "wrb_0541"),
    ("camera_l", 22, "wrb_0390", "wrb_0652", "wrb_0079"),
    ("camera_r", 16, "wrb_0246", "wrb_0613", "wrb_0336"),
]
VIEW = (
    "trim=end_frame=32,setpts=PTS-STARTPTS,"
    "scale=360:216:force_original_aspect_ratio=increase:flags=lanczos,"
    "crop=360:216,setsar=1"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(path):
    return {r["pair_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def combine(left, right, path):
    args = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(left),
        "-i",
        str(right),
    ]
    filters = f"[0:v:0]{VIEW}[l];[1:v:0]{VIEW}[r];[l][r]hstack=shortest=1[v]"
    args += ["-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[v]"]
    args += ["-map_metadata", "-1", "-an", "-c:v", "libx264", "-threads", "1"]
    args += ["-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    subprocess.run(args, check=True)
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )
    (stream,) = json.loads(probe)["streams"]
    keys = ["codec_name", "width", "height", "avg_frame_rate", "nb_read_frames"]
    if [stream[k] for k in keys] != ["h264", 720, 216, "15/1", "32"]:
        raise ValueError(f"Unexpected video format or timing for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Cache from ../../source/prepare.py")
    parser.add_argument("output", type=Path, nargs="?", default=HERE)
    args = parser.parse_args()
    rows = index(args.source / "manifest.jsonl")
    groups = index(args.source / "scene_groups.jsonl")
    (args.output / "media").mkdir(parents=True, exist_ok=True)
    clips = []
    families = set()
    for command, block, first, second, fresh in PACKET:
        for pair_id in (first, second, fresh):
            row = rows[pair_id]
            family = groups[pair_id]["group_id"]
            if row["actions"][:4] != [command] * 4 or row["frames_per_action"] != 8:
                raise ValueError(f"{pair_id} must begin with 32 frames of {command}")
            scene = digest(args.source / row["input_image"])
            if row["scene_id"] != scene or groups[pair_id]["scene_id"] != scene:
                raise ValueError(f"Source scene mismatch for {pair_id}")
            if family in families:
                raise ValueError(f"Repeated scene family for {pair_id}")
            families.add(family)
            left, right = (args.source / row[side] for side in ("left", "right"))
            relative = f"media/{pair_id}.mp4"
            path = args.output / relative
            combine(left, right, path)
            clips.append(
                {
                    "id": pair_id,
                    "scene": scene,
                    "family": family,
                    "action": COMMANDS[command],
                    "cohort": "new" if pair_id == fresh else "matched",
                    "block": None if pair_id == fresh else block,
                    "path": relative,
                    "source_left_sha256": digest(left),
                    "source_right_sha256": digest(right),
                    "sha256": digest(path),
                }
            )
    catalog = json.dumps(clips, indent=2)
    version = hashlib.sha256((REV + catalog).encode()).hexdigest()
    (args.output / "catalog.js").write_text(
        f'globalThis.DuetClips = {catalog};\nglobalThis.DuetVersion = "{version}";\n'
    )


if __name__ == "__main__":
    main()
