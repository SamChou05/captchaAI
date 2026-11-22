"""Render six-frame strips and the original blinded prompts in an external directory."""

import argparse
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from design import CODES, design, paired_key, table

FRAMES = (0, 6, 12, 19, 25, 31)
W, H = 230, 144
NROWS = 4

PROMPT = """You are judging visible camera motion in short video excerpts. Each row is a different scene. Its six frames are ordered from earliest on the left to latest on the right over about two seconds. For each row independently, describe your uncertainty about the camera’s dominant apparent motion. Consider how the viewpoint moves through the scene, including depth and parallax. Dynamic subjects may move independently. Base each judgment on the displayed frames.

The codes describe camera motion from the viewpoint of someone holding the camera.

- sl and sr mean slide sideways to the camera’s left or right.
- yl and yr mean turn the viewing direction left or right.
- f and b mean advance toward or retreat from the scene.
- pu and pd mean tilt the viewing direction upward or downward.
- s means the camera appears stationary.
- o means another motion, e.g. an obvious combination.
- u means unable to tell.

Distribute 100 confidence points among the plausible codes for each row, omitting codes with zero points. If you can identify a direction and have doubts about the type of motion, share points between plausible codes. If the clip gives you very little information, u is available. Also estimate the amount of visible camera movement on a 0–4 scale (0 stationary, 1 subtle, 2 moderate, 3 large, 4 very large).

View sheet_01.jpg through sheet_{nsheets:02d}.jpg in order using the image viewer, one or two sheets per tool call for readability. Use only those images and these instructions. Work independently in this directory, without reading other materials, running visual analysis software, searching the web, or consulting other readers. Record each answer at the time of viewing. Write all {nitems} rows to answers.txt in this directory, one line per row with the identifier, movement amount and code=points entries separated by spaces, e.g. Q01 2 pd=60 b=30 u=10. Finish with a brief note describing any procedural issues.
"""


INTRO = """Each question shows two versions of the same scene, A above B. Each row is a short clip shown as six frames in time order over about two seconds. Judge the camera motion from the viewpoint of the person holding the camera. Consider how the view moves through the scene, including depth and parallax. Individual objects may move independently. Focus on the clarity of camera movement.
"""
LEGEND = """
Use these movement codes.

- sl and sr mean slide sideways to the camera’s left or right.
- yl and yr mean turn the viewing direction left or right.
- f and b mean advance toward or retreat from the scene.
- pu and pd mean tilt the viewing direction upward or downward.
"""
BLIND = """
Imagine you can drag the clearer clip onto the camera movement you felt. Pick the clip in which you can more clearly tell what the camera is doing, then identify the motion of that chosen clip. Choose A or B even if both appear to move the same way when you can tell the motion more clearly in one. Use T if equally clear or unable to select a clearer clip. For the movement use one code above or u if unsure. Use u whenever you select T.

Write one answer per question to answers.txt in this folder with question ID, clip and movement code separated by spaces, e.g. Q01 B yl or Q02 T u.
"""
INFORMED = """
Read commands.txt to see the requested camera motion for each question. Pick the clip that carries out this movement more clearly. Choose A or B even if both appear to move the same way when one shows the requested movement more clearly. Use T if equally clear or unable to select a clearer clip.

Write one answer per question to answers.txt in this folder with question ID and clip separated by a space, e.g. Q01 B or Q02 T.
"""
INSTRUCTIONS = """
View sheet_01.jpg through sheet_27.jpg in order using the image viewer, one or two sheets per tool call for readability. There are 54 questions. Stay entirely within this folder. Base judgments on these materials. Work independently without consulting other material, running image analysis software, searching the web or consulting other readers. Record answers as you go. Finish with a brief note describing any procedural issues.
"""


def decode(path, start):
    filt = "+".join(f"eq(n,{start + i})" for i in FRAMES)
    vf = f"select='{filt}',scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
    output = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-filter_threads",
            "1",
            "-vf",
            vf,
            "-vsync",
            "0",
            "-frames:v",
            str(len(FRAMES)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "pipe:1",
        ]
    )
    size = W * H * 3
    assert len(output) == size * len(FRAMES), path
    return [
        Image.frombytes("RGB", (W, H), output[k : k + size])
        for k in range(0, len(output), size)
    ]


def render(folder, items, *, paired=False):
    left = 73 if paired else 58
    row_height = H + (4 if paired else 8)
    center_gap = 22 if paired else 0
    size = (left + len(FRAMES) * (W + 2), NROWS * row_height + center_gap)
    try:
        font = ImageFont.truetype("Arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    with ThreadPoolExecutor(max_workers=4) as pool:
        _, paths, starts = zip(*items)
        frames = pool.map(decode, paths, starts)
        for n in range(0, len(items), NROWS):
            sheet = Image.new("RGB", size, (238, 238, 238))
            draw = ImageDraw.Draw(sheet)
            for i, (label, _, _) in enumerate(items[n : n + NROWS]):
                y = i * row_height + (center_gap if i >= 2 else 0)
                draw.text(
                    (6 if paired else 7, y + H // 2 - 10),
                    label,
                    fill=(10, 10, 10),
                    font=font,
                )
                for j, frame in enumerate(next(frames)):
                    sheet.paste(frame, (left + j * (W + 2), y))
            sheet.save(
                folder / f"sheet_{n // NROWS + 1:02d}.jpg", quality=93, subsampling=0
            )


def build(source, output):
    manifest = table(source, "manifest")
    packets = defaultdict(list)
    for row in design(source):
        video = source / manifest[row["pair_id"]][row["side"]]
        folder = output / row["cohort"] / f"reader{row['reader']}"
        packets[folder].append((row["qid"], video, row["start"]))
    for folder, items in packets.items():
        folder.mkdir(parents=True, exist_ok=True)
        nsheets = (len(items) + NROWS - 1) // NROWS
        prompt = PROMPT.format(nsheets=nsheets, nitems=len(items))
        (folder / "instructions.md").write_text(prompt)
        render(folder, items)


def build_paired(source, output):
    layout = paired_key(source)
    manifest = table(source, "manifest")
    p1, p2 = output / "reader1", output / "reader2"
    for folder, task in ((p1, BLIND), (p2, INFORMED)):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "instructions.md").write_text(INTRO + LEGEND + task + INSTRUCTIONS)
    items = []
    commands = []
    for r in layout:
        scene = manifest[r["pair_id"]]
        qid = r["qid"]
        cmd = CODES[scene["actions"][0]]
        commands.append(f"{qid} {cmd}\n")
        for option in ("A", "B"):
            items.append((f"{qid} {option}", source / scene[r[option]], 0))
    (p2 / "commands.txt").write_text("".join(commands))
    render(p1, items, paired=True)
    for path in p1.glob("sheet_*.jpg"):
        (p2 / path.name).write_bytes(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Build the two comparative-clarity packets",
    )
    args = parser.parse_args()
    run = build_paired if args.paired else build
    run(args.source, args.output)
