"""Shared question ordering, scene groups and labels for the ACaM study."""

import hashlib
import json
import random

AXES = [
    "Push in",
    "Pull out",
    "Truck left",
    "Truck right",
    "Pan left",
    "Pan right",
    "Tilt up",
    "Tilt down",
]
TOKEN_MAP = dict(
    zip(
        (
            "forward",
            "backward",
            "left",
            "right",
            "camera_l",
            "camera_r",
            "camera_up",
            "camera_down",
        ),
        AXES,
    )
)
# Zero-based indices in the pinned table. At least five geometrically consistent SIFT matches.
RELATED = [
    (889, 890),
    (708, 709),
    (277, 278),
    (34, 35),
    (1149, 1150),
    (808, 859),
    (46, 777),
    (331, 430),
]


def table(path):
    with path.open() as f:
        return list(map(json.loads, f))


def gold(r):
    return r["options"][r["correct_answer"]]


def sample(questions):
    indices = [i for i, r in enumerate(questions) if gold(r) in AXES]
    assert len(indices) == 586
    return random.Random(202611209).sample(indices, 64)


def world_train(directory):
    groups = {
        r["pair_id"]: r["group_id"] for r in table(directory / "scene_groups.jsonl")
    }
    for pair in table(directory / "manifest.jsonl"):
        token = pair["actions"][0]
        digest = hashlib.sha256(
            ("joystick-split-v1:" + groups[pair["pair_id"]]).encode()
        ).digest()
        if (
            int.from_bytes(digest[:4], "big") % 20 < 10
            and token in TOKEN_MAP
            and pair["actions"][:4] == [token] * 4
        ):
            for side in ("left", "right"):
                yield pair["pair_id"], side, directory / pair[side], TOKEN_MAP[token]
