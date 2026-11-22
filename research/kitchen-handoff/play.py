"""Render and advance the six paused boards for the visual observer."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from engine import MOVE
from handoff import ACTIONS, room, scripted


def render(kitchen, s):
    im = Image.new("RGBA", (300, 240))

    def tile(key, position):
        sprite = (
            Image.open(kitchen.assets / (key + ".png"))
            .convert("RGBA")
            .resize((60, 60), Image.Resampling.NEAREST)
        )
        im.alpha_composite(sprite, (position[0] * 60, position[1] * 60))

    for y, row in enumerate(kitchen.game.terrain_mtx):
        for x, c in enumerate(row):
            tile(
                "terrain/"
                + {
                    " ": "floor",
                    "O": "onions",
                    "P": "pot",
                    "S": "serve",
                    "D": "dishes",
                    "X": "counter",
                }[c],
                (x, y),
            )
    for p, hat in zip(s.players, ("blue", "green")):
        name = (
            "chefs/"
            + dict(zip(MOVE[:4], ("NORTH", "SOUTH", "EAST", "WEST")))[p.orientation]
        )
        ob = p.held_object
        sprite = (
            "" if ob is None else "-soup-onion" if ob.name == "soup" else "-" + ob.name
        )
        tile(name + sprite, p.position)
        tile(name + "-" + hat + "hat", p.position)
    for pos, o in s.objects.items():
        name = o.name
        if name == "soup":
            name = (
                f"soup-onion-{o.state[1]}-cooking"
                if pos == (2, 0)
                else "soup-onion-dish"
            )
        tile("objects/" + name, pos)
    return im.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("moves", nargs="*", default=[])
    args = ap.parse_args()
    kitchen = room(args.cache)
    folder = args.file.resolve().parent
    if args.file.suffix != ".json":
        ap.error("use a .json file for the action history")
    folder.mkdir(exist_ok=True, parents=True)
    hist = json.loads(args.file.read_text()) if args.file.exists() else [""] * 6
    if args.moves:
        if len(args.moves) != 6:
            ap.error("pass one sequence per board, in numeric order")
        new = ["" if x == "_" else x for x in args.moves]
        if any(
            not set(b) <= set(ACTIONS) or len(a) + len(b) > 16
            for a, b in zip(hist, new)
        ):
            ap.error("actions UDRLI. and 16 ticks maximum")
        hist = [a + b for a, b in zip(hist, new)]
    sheet = Image.new("RGB", (920, 560), "#f8f8ed")
    d = ImageDraw.Draw(sheet)
    for i, a in enumerate(hist):
        s, success = scripted(kitchen, i, a)
        status = f"done at {success}" if success else f"tick {len(a)} of 16"
        x = 4 + (i % 3) * 306
        y = 2 + (i // 3) * 278
        d.text((x, y), f"Board {i + 1}    {status}", font_size=19, fill="black")
        sheet.paste(render(kitchen, s), (x, y + 30))
    output = args.file.with_suffix(".png")
    sheet.save(output)
    args.file.write_text(json.dumps(hist))
    print(output)


if __name__ == "__main__":
    main()
