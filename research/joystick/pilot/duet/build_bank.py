"""Build the shared Duet viewer using the local 64-pair VBench Wan bank."""

import argparse
import hashlib
import json
import secrets
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
# Published by ../../same-model/prepare.py.
BANK_SHA256 = "9c458e30339cb006a10e50a5a2c5aecf8e78312c8b60da2ec02bdf2467fbfbb8"
PREFIX_FRAMES = 34
ACTIONS = {"L": "turn_left", "R": "turn_right", "U": "tilt_up", "D": "tilt_down"}
VIEW = (
    "scale=360:216:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,"
    "pad=360:216:(ow-iw)/2:(oh-ih)/2,setsar=1"
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ffmpeg(*args):
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", *args]
    )


def decoded_frames(path):
    # Includes each decoded frame's presentation time in the stream time base.
    hashes = ffmpeg("-i", path, "-f", "framemd5", "-").decode()
    lines = hashes.splitlines()
    if "#tb 0: 1/16" not in lines or "#dimensions 0: 720x216" not in lines:
        raise ValueError(f"Unexpected rendition format in {path}")
    return [line for line in lines if line and not line.startswith("#")]


def render(row, source, target):
    pair = row["pair_id"]
    inputs = []
    for side in ("A", "B"):
        clip = row[side]
        path = source / clip["video"]
        if digest(path.read_bytes()) != clip["sha256"]:
            raise ValueError(f"Source checksum mismatch in {path}")
        inputs.extend(["-threads", "1", "-i", path])

    full = target / "media" / f"{pair}_full.mp4"
    short = target / "media" / f"{pair}.mp4"
    filters = f"[0:v:0]{VIEW}[a];[1:v:0]{VIEW}[b];[a][b]hstack=shortest=1[v]"
    args = ["-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[v]"]
    args += ["-map_metadata", "-1", "-an", "-c:v", "libx264", "-threads", "1"]
    # Disable B-frames so packet order equals display order and the cut is exact.
    args += ["-bf", "0", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    ffmpeg(*inputs, *args, full)
    ffmpeg(
        "-i",
        full,
        "-c:v",
        "copy",
        "-frames:v",
        str(PREFIX_FRAMES),
        "-movflags",
        "+faststart",
        short,
    )
    frames = decoded_frames(full)
    if len(frames) != 81 or decoded_frames(short) != frames[:PREFIX_FRAMES]:
        raise ValueError(f"Frame count or decoded prefix mismatch in {pair}")
    return {
        "id": pair,
        "scene": digest(row["image"].encode()),
        "action": ACTIONS[row["command"]],
        "cohort": "same-model",
        "path": short.relative_to(target).as_posix(),
        "fullPath": full.relative_to(target).as_posix(),
        "source_left_sha256": row["A"]["sha256"],
        "source_right_sha256": row["B"]["sha256"],
        "sha256": digest(short.read_bytes()),
        "full_sha256": digest(full.read_bytes()),
    }


def build(source, target):
    manifest = (source / "bank64.json").read_bytes()
    if digest(manifest) != BANK_SHA256:
        raise ValueError("Expected the pinned 64-pair manifest. See BANK.md.")
    rows = json.loads(manifest)
    (target / "media").mkdir()
    with ThreadPoolExecutor(max_workers=4) as pool:
        clips = list(pool.map(lambda row: render(row, source, target), rows))
    catalog = json.dumps(clips, indent=2)
    version = digest(catalog.encode())
    (target / "catalog.js").write_text(
        f'globalThis.DuetBank = "wan";\nglobalThis.DuetVersion = "{version}";\n'
        f"globalThis.DuetClips = {catalog};\n"
    )
    return version


def copy_viewer(target):
    html = (
        (HERE / "index.html")
        .read_text()
        .replace('href="../pilot.css"', 'href="pilot.css"')
    )
    (target / "index.html").write_text(html)
    for name in ("duet.js", "duet.css", "BANK.md"):
        shutil.copyfile(HERE / name, target / name)
    for name in ("pilot.css", "font.woff2", "FONT-LICENSE"):
        shutil.copyfile(HERE.parent / name, target / name)


def write_session_links(target):
    # The viewer decodes the first hex digit into arm (low bit) and packet (high bits).
    links = [f"index.html#p={i:x}{secrets.token_hex(16)[1:]}\n" for i in range(16)]
    secrets.SystemRandom().shuffle(links)
    with (target / "session-links.txt").open("x") as file:
        file.writelines(links)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Directory containing bank64.json and media64/"
    )
    parser.add_argument("output", type=Path, help="New directory outside the project")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a fresh output directory. {output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp)
        copy_viewer(target)
        version = build(args.source, target)
        write_session_links(target)
        target.rename(output)
    print(
        f"Verified 64 pairs and their {PREFIX_FRAMES}-frame prefixes. Catalog {version}"
    )
    print(output / "index.html")


if __name__ == "__main__":
    main()
