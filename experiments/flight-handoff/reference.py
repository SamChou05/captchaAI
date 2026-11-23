"""Fetch and audit the original WGE flight.Alaska-auto demonstration set."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


REVISION = "6506e1a444f32af99c487bd59be5b925476d9108"
TASK = "flight.Alaska-auto"
DIRECTORY = "2017-10-16_second-turk/" + TASK
SOURCE = f"https://raw.githubusercontent.com/stanfordnlp/miniwob-plusplus-demos/{REVISION}/{DIRECTORY}"
CACHE = Path(__file__).resolve().parent / ".local" / "reference"

# Git blob identifiers of every recording in the original default task directory.
BLOBS = {
    "1024010600": "a68b0e598be1e7459333337467825eb736a97343",
    "1024100131": "99b6d5be73ac4218daf626d80342466c549fed9e",
    "1024100338": "79d1b2a525fd2850318ccb04481fb6387bba2a0a",
    "1025093445": "97a5b277f135f0ef48c1976989265dc077133532",
    "1025093517": "c614e8197b323b182625cd322eccd80eaec9d589",
    "1025093600": "db922e65850444bd8ef7974c42874b49cb5fd5e0",
    "1025093702": "7b9ea512b388d9cba098f1e971e035909352ca6e",
    "1025093738": "109e18502d400b8aefa8eee7d8d17983da58d720",
    "1025093950": "84edb63ec8055ba25028c12b0365f63d05dc136e",
    "1025100117": "3fcb6c38541760e73bc8a7776d93eb2410195b8c",
}


def checked_recording(recording_id, expected_blob, offline):
    name = f"{TASK}_{recording_id}.json"
    path = CACHE / name
    cached = path.is_file()
    if cached:
        data = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"Missing cached recording {path}. Run once without --offline.")
    else:
        with urlopen(f"{SOURCE}/{name}", timeout=30) as response:
            data = response.read()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    if blob != expected_blob:
        raise ValueError(f"{name}: expected Git blob {expected_blob}, received {blob}")
    recording = json.loads(data)
    if recording.get("taskName") != TASK:
        raise ValueError(f"{name}: incorrect task")
    if not cached:
        CACHE.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(dir=CACHE, delete=False)
        temporary_path = Path(temporary.name)
        try:
            with temporary as tmp:
                tmp.write(data)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return recording


def summarize(recording):
    states = recording["states"]
    times = [state["time"] for state in states]
    if not times or times != sorted(times):
        raise ValueError("Invalid recorder timestamps")
    # The recorder logs both capture and bubble phases. Count the capture phase
    # once per browser click. This is distinct from the paper's agent-action count.
    clicks = sum(1 for state in states if (action := state.get("action"))
                 and action["type"] == "click" and action.get("timing") == 1)
    return {
        "raw_reward": recording["rawReward"],
        "event_states": len(states),
        "clicks_capture_phase": clicks,
        "first_to_last_event_ms": times[-1] - times[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Read only the verified local cache.")
    args = parser.parse_args()
    try:
        rows = {key: summarize(checked_recording(key, blob, args.offline))
                for key, blob in BLOBS.items()}
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Reference preflight failed: {exc}\n")

    count = len(rows)
    print(json.dumps({
        "task": TASK, "source_revision": REVISION, "source_directory": DIRECTORY,
        "whole_demonstrations": count,
        "recorded_full_reward": sum(row["raw_reward"] == 1 for row in rows.values()),
        "mean_recorded_raw_reward": sum(row["raw_reward"] for row in rows.values()) / count,
        "recordings": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
