"""Read fixed human click alternatives from the public AgentNetBench archive."""

import json
import random
from pathlib import Path

ARCHIVE = Path(__file__).parent / ".work/bench.zip"
SEED = 6315
SAMPLE = 100


def inside(point, b):
    return (
        point is not None
        and b[0] <= point[0] <= b[0] + b[2]
        and b[1] <= point[1] <= b[1] + b[3]
    )


def overlap(a, b):
    return min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0]) and min(
        a[1] + a[3], b[1] + b[3]
    ) > max(a[1], b[1])


def boxes(option):
    if len(option) == 1 and option[0]["type"] == "click":
        return [b["rel_bbox"] for b in option[0]["metadata"]["bboxes"]]
    return []


def data(z):
    items = []
    for path in sorted(z.namelist()):
        if not (path.startswith("test_data/s_") and path.endswith(".json")):
            continue
        task = json.loads(z.read(path))
        history = []
        for step in task["steps"]:
            orig = boxes(step["ground_truth_actions"])
            if orig:
                alt = [
                    b for opt in step.get("alternative_options", []) for b in boxes(opt)
                ]
                alt_point = None
                if alt:
                    alt_option = next(
                        o for o in step.get("alternative_options", []) if boxes(o)
                    )
                    point = alt_option[0]["params"]["position"]
                    alt_point = (point["x"], point["y"])
                place = step["ground_truth_actions"][0]["params"]["position"]
                ref = (place["x"], place["y"])
                # Prefer the box containing the actual demonstrated point. Use
                # first listed box in case of a tie or inconsistent annotation.
                anchor = next((b for b in orig if inside(ref, b)), orig[0])
                items.append(
                    dict(
                        id=step["image"],
                        task=task["task_id"],
                        goal=task["high_level_task_description"],
                        history=history[-5:],
                        anchor=anchor,
                        orig=orig,
                        alt=alt,
                        ref=ref,
                        alt_point=alt_point,
                        distinct=bool(alt) and not overlap(alt[0], anchor),
                        low=step["inner_monologue"]["low_level_instruction"],
                        multi=len(orig) + len(alt) > 1,
                    )
                )
            history.append(step["inner_monologue"]["low_level_instruction"])
    assert len(items) == 850 and len({v["id"] for v in items}) == 850
    return items


def cohort(z):
    rows = data(z)
    multi = [v for v in rows if v["multi"]]
    controls = random.Random(SEED).sample([v for v in rows if not v["multi"]], SAMPLE)
    return multi + controls
