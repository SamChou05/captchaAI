"""Make the blinded, local two-animation packet and its separate answer key."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from fetch import WORK, digest, readjson, write

QUESTION = "Which animation shows the blue door opening around its intended hinge? Choose A or B."
C = (241, 243, 244)
PACKET = Path("packet")


def frame(paths):
    width = 260
    height = 32 + width * len(paths[0])
    canvas = Image.new("RGB", (2 * width, height), C)
    draw = ImageDraw.Draw(canvas)
    draw.line((width, 0, width, height), fill=(178, 182, 187))
    for k, sequence in enumerate(paths):
        draw.text(
            (k * width + width / 2, 16),
            "AB"[k],
            font=ImageFont.load_default(size=24),
            anchor="mm",
            fill=(25, 30, 40),
        )
        for j, p in enumerate(sequence):
            with Image.open(p) as src:
                canvas.paste(src, (k * width, 32 + j * width))
    return canvas


def main():
    packet = []
    key = {}
    output = PACKET / "public"
    output.mkdir(parents=True, exist_ok=True)
    reverse_dir = WORK / "swapped"
    reverse_dir.mkdir(exist_ok=True)
    refs = {r["id"]: r for r in readjson(WORK / "hinges.json")}
    for i, job in enumerate(readjson(WORK / "jobs.json"), 1):
        uid = f"J{i:03d}"
        target = output / (uid + ".gif")
        index = job["id"]
        r = refs[index]
        rev = int(digest(index.encode()), 16) % 2
        use = r["key"] ^ rev
        key[uid] = dict(source=index, pivot_match="AB"[use], range_and_pivot_valid=r["candidate_valid"])
        paths = [[WORK / "frames" / index / f"{j}_{s}.png" for s in range(9)] for j in range(2)]
        picks = [[p[j] for j in (0, 4, 8)] for p in paths]
        frame(picks).save(output / (uid + ".png"))
        frame(picks[::-1]).save(reverse_dir / (uid + ".png"))
        if not target.exists():
            frames = [frame([[a], [b]]) for a, b in zip(*paths)]
            duration = [250] + [90] * 7 + [350] + [90] * 7
            frames += frames[-2:0:-1]
            frames[0].save(target, save_all=True, append_images=frames[1:], duration=duration, loop=0)
        packet.append(dict(id=uid, animation=uid + ".gif", sheet=uid + ".png"))
    write(output / "manifest.json", packet)
    (output / "instructions.txt").write_text(QUESTION + "\n")
    write(PACKET / "key.json", key)
    print(len(packet))


if __name__ == "__main__":
    main()
