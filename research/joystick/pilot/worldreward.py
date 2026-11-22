"""Make a label-blind manifest of pure, 32-frame WorldReward-Bench prefixes."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

COMMANDS = {
    "left": "left",
    "right": "right",
    "forward": "forward",
    "backward": "backward",
    "camera_l": "turn_left",
    "camera_r": "turn_right",
    "camera_up": "tilt_up",
    "camera_down": "tilt_down",
}
REV = "4a4dae3c940f234944bd2151f17cfbb1bfab8049"
SOURCE = "CodeGoat24/WorldReward-Bench"


def digest(token):
    return hashlib.sha256(("joystick-pilot-v1:" + token).encode()).hexdigest()


def select(rows, count):
    seen = set()
    for command, action in COMMANDS.items():
        eligible = [
            r
            for r in rows
            if r["frames_per_action"] == 8 and r["actions"][:4] == [command] * 4
        ]
        n = 0
        for row in sorted(eligible, key=lambda r: digest(r["pair_id"])):
            if row["scene_id"] in seen:
                continue
            seen.add(row["scene_id"])
            side = ["left", "right"][int(digest("side:" + row["pair_id"]), 16) % 2]
            yield row, side, action
            n += 1
            if n == count:
                break
        if n < count:
            raise ValueError(f"Not enough distinct scenes for {action}")


def controls(manifest, output, count):
    rows = json.loads(manifest.read_text())
    usage = {}
    for action in COMMANDS.values():
        candidates = sorted(
            (c for c in rows if c["action"] == action and c["kind"] == "reference"),
            key=lambda c: (usage.get(c["scene"], 0), digest(c["id"])),
        )
        if not candidates:
            raise ValueError(f"No reference for {action}")
        for row in candidates[:count]:
            key = row["scene"]
            usage[key] = usage.get(key, 0) + 1
            path = "ref-" + digest(row["id"])[:16] + ".mp4"
            source = manifest.parent / row["path"]
            # Use the same 32 rendered poses over 2.133s as the generated set.
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-frames:v",
                    "32",
                    "-vf",
                    "settb=1/15,setpts=N",
                    "-r",
                    "15",
                    "-an",
                    "-map_metadata",
                    "-1",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "1",
                    "-crf",
                    "25",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output / path),
                ],
                check=True,
            )
            yield dict(
                id=row["id"],
                scene=key,
                kind="reference",
                action=action,
                path=path,
                origin=dict(
                    dataset="local rendered controls",
                    frame_count=32,
                    rate=15,
                    input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Local directory with label-free manifest.jsonl and videos",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-action", default=2, type=int)
    parser.add_argument(
        "--controls", type=Path, help="Rendered 32-frame reference manifest"
    )
    args = parser.parse_args()
    if args.per_action < 1:
        parser.error("--per-action must be positive")
    rows = [
        json.loads(l) for l in (args.source / "manifest.jsonl").read_text().splitlines()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    clips = []
    for row, side, action in select(rows, args.per_action):
        source = args.source / row[side]
        uid = "wr-" + row["pair_id"] + "-" + side
        path = uid + ".mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-frames:v",
                "32",
                "-vf",
                "scale=400:-2:flags=lanczos",
                "-an",
                "-map_metadata",
                "-1",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-preset",
                "medium",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(args.output / path),
            ],
            check=True,
        )
        clips.append(
            dict(
                id=uid,
                path=path,
                action=action,
                scene=row["scene_id"],
                kind="generated",
                origin=dict(
                    dataset=SOURCE,
                    revision=REV,
                    source_path=row[side],
                    pair_id=row["pair_id"],
                    side=side,
                    first_frame=0,
                    frame_count=32,
                    rate=15,
                    input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                ),
            )
        )
    if args.controls:
        clips.extend(controls(args.controls, args.output, args.per_action))
    (args.output / "manifest.json").write_text(json.dumps(clips, indent=2) + "\n")


if __name__ == "__main__":
    main()
