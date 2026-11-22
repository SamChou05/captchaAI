"""Read the fixed household subset and locate its gallery frames."""

import hashlib
import json

IDS_SHA256 = "721f32f74d16019c6fffe6aa563540ae3d233a4bf142db49edaadc78557396a6"


def ids(source):
    with (source / "tracks.jsonl").open() as f:
        keys = [row["id"] for row in map(json.loads, f)]
    assert len(keys) == len(set(keys)) == 123
    assert hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest() == IDS_SHA256
    return keys


def manifest(source, key):
    return json.loads((source / "cache/gallery" / key / "manifest.json").read_text())


def frame_paths(source, key):
    event = manifest(source, key)
    entries = [
        item
        for item in event["frames"]
        if event["observation"] <= item["index"] <= event["contact"]
    ]
    assert len(entries) == 16
    assert (
        entries[0]["index"] == event["observation"]
        and entries[-1]["index"] == event["contact"]
    )
    return [
        source / "cache/gallery" / item["src"].split("/data/explorer/")[1]
        for item in entries
    ]
