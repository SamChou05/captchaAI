"""Recreate the blinded packets from the archived frame indices and source clips."""

import argparse
import csv
import gzip
import hashlib
import io
import random
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import av
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ARMS = ("full", "short")
WIDTH, HEIGHT, GAP, GUTTER = 220, 160, 2, 32
SEED = 491832


def frames(item, clips):
    if clips:
        data = (clips / (item["clip"] + ".mp4")).read_bytes()
    else:
        with urlopen(item["url"], timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"Source changed for clip {item['clip']}")

    indices = {arm: list(map(int, item[arm].split())) for arm in ARMS}
    wanted = set(indices["full"] + indices["short"])
    selected = {}
    with av.open(io.BytesIO(data)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 2
        for index, frame in enumerate(video.decode(stream)):
            if index in wanted:
                scale = min(WIDTH / frame.width, HEIGHT / frame.height)
                selected[index] = frame.to_image(
                    width=round(frame.width * scale), height=round(frame.height * scale)
                )
    return {arm: [selected[index] for index in indices[arm]] for arm in ARMS}


def sheet(order, media, arm):
    size = (GUTTER + 8 * (WIDTH + GAP), 4 * (HEIGHT + GAP))
    out = Image.new("RGB", size, (35, 35, 35))
    font = ImageFont.load_default(size=21)
    for row, (letter, clip) in enumerate(order):
        top = row * (HEIGHT + GAP)
        ImageDraw.Draw(out).text((5, top + HEIGHT // 2 - 12), letter, font=font)
        for col, pic in enumerate(media[clip][arm]):
            left = GUTTER + col * (WIDTH + GAP)
            out.paste(
                pic, (left + (WIDTH - pic.width) // 2, top + (HEIGHT - pic.height) // 2)
            )
    return out


def render(clips):
    scenes = defaultdict(list)
    with gzip.open(HERE / "media.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            scenes[row["scene"]].append(row)
    names = sorted(scenes)
    random.Random(SEED).shuffle(names)
    mapping = []
    instructions = (HERE / "instructions.txt").read_text()
    for packet, (start, stop) in enumerate(((0, 9), (9, 17), (17, 25)), 1):
        aliases = [f"S{i + 1:02}" for i in range(start, stop)]
        for arm in ARMS:
            folder = Path(arm, str(packet))
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "instructions.txt").write_text(
                instructions.replace("SCENES", ", ".join(aliases))
            )
        for alias, scene in zip(aliases, names[start:stop], strict=True):
            media = {item["clip"]: frames(item, clips) for item in scenes[scene]}
            for arm in ARMS:
                order = sorted(media)
                random.Random(f"{SEED}-{arm}-{scene}").shuffle(order)
                labeled = list(zip("ABCDEFGHIJKL", order, strict=True))
                for letter, clip in labeled:
                    mapping.append((arm, packet, alias, letter, scene, clip))
                for i in range(3):
                    path = Path(arm, str(packet), f"{alias}_{i + 1}.jpg")
                    sheet(labeled[i * 4 : i * 4 + 4], media, arm).save(path, quality=92)
    with open("mapping.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "packet", "scene_id", "candidate", "scene", "clip"])
        writer.writerows(sorted(mapping))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clips",
        type=Path,
        help="Local clip directory. Omit to download from the source.",
    )
    render(parser.parse_args().clips)
