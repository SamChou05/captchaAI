"""Verify first shots and optionally render both Virtual Tools observer packets.

Requires Python 3.10+ and Node. Rendering additionally requires @napi-rs/canvas
(0.1.100 for the original run) on NODE_PATH. Pass the tool-games checkout
at 7ecea95efb3d61370779b274292db26728df53ae as the source directory.
"""

import argparse
import csv
import json
import random
import runpy
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay

FIRST_INSTRUCTIONS = (
    "Choose exactly one of the three blue tools and specify where to release it "
    "to achieve the goal printed above the scene. The scene is frozen until "
    "release. The tool enters with its displayed orientation, at rest. Gravity "
    "then pulls down. Red and blue objects move and collide. Black walls and "
    "surfaces are fixed. A shaded green goal marks a target region. Gray blocked"
    " regions forbid placement, but let objects move through afterward. The tool"
    " must fit inside the room in free space without overlapping solid objects "
    "or blocked regions. The small + marks the release point on each tool. Tools"
    " are drawn to scale. Use the rulers around the 600-by-600 room. The origin "
    "(0,0) is its upper-left corner, x increases to the right and y increases "
    "downward. Give one answer per room using the image ID, tool number (1, 2, "
    "or 3), x and y in room coordinates. No retries or feedback.\n"
)

STEERING_INSTRUCTIONS = (
    "Each card shows a failed placement, followed by its consequences after 0.5,"
    " 1.5 and 4 seconds. The purple object is the tool. The + in the first panel"
    " marks the original release point. The black surfaces are fixed; red, blue "
    "and purple objects move under gravity. The objective is printed at the top."
    " Imagine that the room resets to the first panel and you release the same "
    "tool, with the same orientation, from a different point. Which compass "
    "direction from the original + would you shift the next release to achieve "
    "the goal? Choose one of E, NE, N, NW, W, SW, S, SE. N means up in the "
    "picture and E means right. Each room is 600 by 600 units. The engine tests "
    "shifts of 15, 45, 90 and 180 units in your chosen direction, measuring from"
    " the original release point, and checks whether any legal shift solves the "
    "room. A release must fit without overlapping solid objects or gray blocked "
    "areas. Give only the card ID and one direction for each image.\n"
)


def read_csv(name):
    with (replay.ROOT / name).open() as f:
        return list(csv.DictReader(f))


def load_scene(source, stage, room):
    layout = replay.ALIASES.get(room, room)
    scene = source / "environment" / "Trials" / stage / (layout + ".json")
    return json.loads(scene.read_text())


def verify_first(source, engine, context, rooms):
    human = defaultdict(list)
    for stage in replay.HUMAN_DATA:
        for (room, _), placements in replay.attempts(source, stage).items():
            human[stage, room].append(placements[0])

    checked = 0
    assert len({r["trial"] for r in rooms}) == len(rooms) == 28
    for r in rooms:
        stage, room = r["stage"], r["trial_name"]
        assert replay.ALIASES.get(room, room) == r["layout"]
        scene = load_scene(source, stage, room)
        scene["world"]["bts"] = 0.01
        # The observer reports screen coordinates. Keep recorded human
        # positions in native coordinates to preserve fractional precision.
        actions = [["obj" + r["tool"], float(r["x"]), 600 - float(r["y"])]]
        players = human[stage, room]
        actions.extend((p["Tool"], float(p["PosX"]), float(p["PosY"])) for p in players)
        program = (
            context.format("./node_modules", json.dumps(scene["world"])) + replay.DRIVER
        )
        outcomes = subprocess.run(
            ["node", "-e", program],
            cwd=engine,
            input=json.dumps({"scene": scene, "steps": actions}),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert (outcomes[0] != "-") == (r["legal"] == "1"), room
        assert (outcomes[0] == "1") == (r["success"] == "1"), room
        assert outcomes[1:] == "".join(
            "1" if p["SuccessPlace"] == "True" else "0" for p in players
        ), room
        wins = outcomes[1:].count("1")
        assert wins == int(r["human_successes"]) and len(players) == int(
            r["human_n"]
        ), room
        assert wins / len(players) == float(r["human_rate"]), room
        assert median(float(p["Time"]) for p in players) == float(
            r["human_median_ms"]
        ), room
        checked += len(players)
    print(
        f"Verified {len(rooms)} model placements and {checked} human first placements."
    )


def render(source, engine, context, output, rooms):
    first = [
        {"id": r["trial"], "scene": load_scene(source, r["stage"], r["trial_name"])}
        for r in rooms
    ]
    # Exclude corrective actions and scores from the input to the renderer.
    failures = [
        (int(r["first_line"]), r["room"], r["tool"], float(r["x"]), float(r["y"]))
        for r in read_csv("placements.csv")
        if r["stage"] == "Validation"
    ]
    assert len(failures) == len({r[0] for r in failures}) == 149
    failures.sort()
    random.Random(679503).shuffle(failures)
    steering = []
    key = []
    for i, (line, room, tool, x, y) in enumerate(failures, 1):
        trial = f"D{i:03}"
        key.append((trial, line))
        steering.append(
            {
                "id": trial,
                "scene": load_scene(source, "Validation", room),
                "tool": tool,
                "x": x,
                "y": y,
            }
        )

    # Load the authors' addTool and PGWorld canvas renderer in the same context.
    js = context.format("./node_modules", json.dumps(first[0]["scene"]["world"]))
    js += "\n" + (replay.ROOT / "render.js").read_text()
    for batch, images, instructions in [
        ("first-shot", first, FIRST_INSTRUCTIONS),
        ("steering", steering, STEERING_INSTRUCTIONS),
    ]:
        folder = output / batch
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["node", "-e", js, str(folder)],
            cwd=engine,
            input=json.dumps(images),
            text=True,
            check=True,
        )
        (folder / "instructions.txt").write_text(instructions)
        print(f"Rendered {len(images)} images in {folder}")
    with (output / "steering-key.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "first_line"])
        writer.writerows(key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--render",
        metavar="OUTPUT_DIR",
        type=Path,
        help="write blinded first-shot and steering folders plus a separate steering key",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    engine = source / "environment" / "pyGameWorld"
    context = runpy.run_path(str(engine / "js_contexts.py"))["context"]
    rooms = read_csv("first-shot.csv")
    verify_first(source, engine, context, rooms)
    if args.render:
        render(source, engine, context, args.render.resolve(), rooms)


if __name__ == "__main__":
    main()
