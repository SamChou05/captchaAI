"""Make blinded image sheets with the count question over each image."""

import json
import random
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def run(name):
    inputs = []
    for gen in ("dalle_3", "imagen_c"):
        inputs.extend(
            map(json.loads, Path(gen + "_manifest.jsonl").read_text().splitlines())
        )
    random.Random({"strict": 59185, "ordinary": 83182}[name]).shuffle(inputs)
    folder = Path("blind", name)
    folder.mkdir(exist_ok=True, parents=True)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    base = "For each question, count visible objects in its image according to the exact question, respecting any specified color. "
    if name == "strict":
        base += "First check whether the image contains any recognizable examples of the exact object asked about, including its specified color if any. A similar shape or a different object does not count. If none are present, answer 0. Otherwise count the matching objects. "
    instructions = (
        base
        + "Respond with a single digit from 0 to 9. Write 9 if there are nine or more. Read sheet01.png through sheet55.png as whole sheets in order using view_image. Each contains eight cases in row-major order, except the last has three. Write answers.csv in this folder, headerless, one row per ID P001 through P435 with the digit, e.g. P001,2. Do not access any other files or sources or use image processing or other agents. Verify count and order."
    )
    (folder / "instructions.txt").write_text(instructions + "\n")
    mapping = {f"P{i:03}": v["id"] for i, v in enumerate(inputs, 1)}
    Path(name + "_map.json").write_text(json.dumps(mapping))
    for i in range(0, len(inputs), 8):
        size = 288
        frame = Image.new("RGB", (4 * (size + 4), 2 * (size + 50)), "white")
        text = ImageDraw.Draw(frame)
        for slot, row in enumerate(inputs[i : i + 8]):
            x = slot % 4 * (size + 4)
            y = slot // 4 * (size + 50)
            q = f"P{i + slot + 1:03} " + row["question"]
            text.multiline_text(
                (x + 2, y + 1),
                textwrap.fill(q, width=30),
                font=font,
                fill="black",
                spacing=1,
            )
            with Image.open(Path("images", row["md5"] + ".png")) as im:
                im = im.convert("RGB")
                im.thumbnail((size, size))
                frame.paste(im, (x + 2 + (size - im.width) // 2, y + 47))
        frame.save(folder / f"sheet{i // 8 + 1:02}.png", compress_level=1)


if __name__ == "__main__":
    for name in ("strict", "ordinary"):
        run(name)
