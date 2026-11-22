"""Extract action prefixes, timing and level-one counts from public demo games only."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/hellohawaii/ARC3-human-think-aloud/resolve/39166afb488d06fe34d19b1ea3c47928ba506c66/"
PREFIX = 16


def get(name, digest=None):
    for attempt in range(4):
        try:
            r = requests.get(BASE + name, timeout=60)
            r.raise_for_status()
            if digest and hashlib.sha256(r.content).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            return r.json()
        except requests.RequestException as exc:
            if attempt == 3 or (
                exc.response is not None and exc.response.status_code in (401, 403, 404)
            ):
                raise
            time.sleep(2**attempt)


def extract(meta):
    name = meta["path"]
    parts = name.split("/")
    game, agent = parts[1], "/".join(parts[2:-1])
    data = get(name, meta["sha256"])
    if parts[-1] == "observed_actions.json":
        rows = [
            {
                "kind": r["kind"],
                "time_ms": r["server_relative_time_ms"],
                "action": r["action"],
                "turn": r["turn"],
            }
            for r in data[:PREFIX]
        ]
        return {"game": game, "actor": agent, "observed": rows}
    human = parts[2] != "llm"
    actions = data["actions"] if human else data["trajectory"]["actions"]
    summary = data if human else data["paper"]
    level = summary["levels"][0] if summary["levels"] else None
    return {
        "game": game,
        "actor": agent,
        "human": human,
        "actions": actions[:PREFIX],
        "level1": level,
        "n_actions": len(actions),
        "n_levels": len(summary["levels"]),
    }


def main(dest):
    dest.mkdir(exist_ok=True, parents=True)
    manifest = get("manifest.json")
    sources = [
        m
        for m in manifest["files"]
        if m["path"].endswith(("/actions.json", "/observed_actions.json"))
    ]
    assert len(sources) == 538

    def write(meta):
        task = dest / meta["path"]
        if not task.exists():
            result = extract(meta)
            task.parent.mkdir(exist_ok=True, parents=True)
            task.write_text(json.dumps(result, allow_nan=False))
        return task.name

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(write, sources), 1):
            if i % 25 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    main(p.parse_args().destination)
