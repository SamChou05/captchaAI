"""Prepare offline renderer jobs and create blinded full-image panels."""

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WORK = Path(".work")
QUESTION = "Which animation shows the blue door opening around its intended hinge? Choose A or B."


def jobs():
    sample = json.loads(Path("sample.json").read_text())
    jobs = []
    for mode in ("flat", "texture"):
        for r in sorted(sample, key=lambda x: x[mode]["id"]):
            a = r[mode]["a_pose"]
            jobs.append(
                dict(
                    id=r[mode]["id"],
                    asset=r["asset"],
                    pid=r["pid"],
                    outward=r["outward"],
                    poses=[r["poses"][a], r["poses"][1 - a]],
                    texture=mode == "texture",
                )
            )
    (WORK / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")


def panel(folder):
    # Same panel layout and poses as the earlier 59-door packet.
    canvas = Image.new("RGB", (520, 812), (241, 243, 244))
    draw = ImageDraw.Draw(canvas)
    draw.line((260, 0, 260, 812), fill=(178, 182, 187))
    for k in range(2):
        draw.text(
            (k * 260 + 130, 16),
            "AB"[k],
            font=ImageFont.load_default(size=24),
            anchor="mm",
            fill=(25, 30, 40),
        )
        for j in range(3):
            with Image.open(folder / f"{k}_{j}.png") as image:
                canvas.paste(image, (k * 260, 32 + j * 260))
    return canvas


def make(mode):
    prefix = "T" if mode == "texture" else "V"
    output = Path("packet") / mode
    output.mkdir(parents=True, exist_ok=True)
    prompt = (
        QUESTION if mode == "flat" else QUESTION.replace("blue door", "moving door")
    )
    (output / "instructions.txt").write_text(prompt + "\n")
    hashes = {}
    for i in range(1, 41):
        uid = f"{prefix}{i:03d}"
        f = output / (uid + ".png")
        panel(WORK / "frames" / uid).save(f)
        hashes[uid] = hashlib.sha256(f.read_bytes()).hexdigest()
    (WORK / (mode + "_panels.json")).write_text(json.dumps(hashes, indent=2) + "\n")
    print(mode, len(hashes))


if __name__ == "__main__":
    if "--jobs" in sys.argv:
        jobs()
    else:
        for mode in ("flat", "texture"):
            make(mode)
