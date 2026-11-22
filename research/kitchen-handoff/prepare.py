"""Fetch pinned study sources and normalize the anonymized human/AI trials."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import requests

MDP_REV = "6eaceb0a9a2501f1b9fccbf4c7016d6662ed1108"
EXP_REV = "e8b03f87d3de2debd1fe74c0e8c0e96bb7707085"
DATA_REV = "55c37ae04e77f867cf452a0df4c98642d2034027"
DATA = (
    "https://raw.githubusercontent.com/HumanCompatibleAI/human_aware_rl/"
    f"{DATA_REV}/human_aware_rl/data/human/anonymized/clean_human_AI_trials.pkl"
)
DATA_HASH = "a83d48e9b509d1a8944169598dccbf6cbf51fa69e3e4975b56165e836577395b"
ARCHIVES = (
    (
        "overcooked_ai",
        MDP_REV,
        "5d9e8df2db4edf4f7d164465c1654fc8878054be1180f5f32cb7f76df5b99e6e",
    ),
    (
        "overcooked-hAI-exp",
        EXP_REV,
        "bfb225758357a8c41ded47850698fae318369baffb9438acadffb2f8f34bd130",
    ),
)


def fetch(url, path, expected_hash):
    if path.exists():
        raw = path.read_bytes()
    else:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        raw = response.content
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {path}")
    if not path.exists():
        path.write_bytes(raw)
    return raw


def prepare(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for name, revision, digest in ARCHIVES:
        url = f"https://codeload.github.com/HumanCompatibleAI/{name}/zip/{revision}"
        source = fetch(url, cache / f"{name}.zip", digest)
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            archive.extractall(cache / "original")
    trials = pd.read_pickle(io.BytesIO(fetch(DATA, cache / "ai.pkl", DATA_HASH)))
    rows = []
    groups = trials.groupby(
        ["workerid_num", "model_type", "layout_name", "player_index"]
    )
    for (person, model, layout, player), data in groups:
        data = data.sort_values("cur_gameloop")
        rows.append(
            {
                "participant": int(person),
                "agent": model,
                "layout": layout,
                "human": int(player),
                "map": data["layout"].iloc[0],
                "actions": data["joint_action"].tolist(),
                "states": data["state"].tolist() + [data["next_state"].iloc[-1]],
                "times": data["time_elapsed"].tolist(),
                "ticks": data["cur_gameloop"].tolist(),
                "rewards": data["reward"].tolist(),
            }
        )
    path = cache / "rows.json"
    path.write_text(json.dumps(rows, separators=(",", ":")))
    print(f"Wrote {len(rows)} episodes to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
