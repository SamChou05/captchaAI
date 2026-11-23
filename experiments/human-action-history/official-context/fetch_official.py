"""Prepare the official test archive locally for evaluation only."""
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import sys

import ijson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import REVISION, URL
from prepare import LOCAL, action_description, digest, normalize_goal, prepare_step, tokens, write_zip

ARCHIVE_SHA256 = "8f5fbe72afab942fe97cdf7fb397e179885d89b5c16862288e9a14bc6d41ca89"
DIRECTORY = LOCAL / "official"
SPLITS = {"test_task": 252, "test_website": 177, "test_domain": 912}


def fetch():
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    archive = DIRECTORY / "test.zip"
    downloaded = archive if archive.exists() else archive.with_suffix(".part")
    if not archive.exists():
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "-L", "--retry", "4", "--retry-all-errors",
                        "-o", str(downloaded), f"{URL}/resolve/{REVISION}/test.zip"], check=True)
    with downloaded.open("rb") as stream:
        if downloaded.stat().st_size != 567745122 or file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Official test archive checksum mismatch")
    if downloaded != archive:
        downloaded.replace(archive)
    return archive


def prepare():
    archive = fetch()
    names = subprocess.check_output(["unzip", "-Z1", archive], text=True).splitlines()
    shards = [(hit.group(1), name) for name in sorted(names)
              if (hit := re.fullmatch(r"(?:data/)?(test_task|test_website|test_domain)/\1_\d+\.json", name))]
    if set(s for s, _ in shards) != set(SPLITS):
        raise ValueError("Unexpected archive member layout: " + str(names[:50]))
    fingerprint = digest(Path(__file__).read_text() + (HERE.parent / "prepare.py").read_text() + ARCHIVE_SHA256)
    cache = DIRECTORY / fingerprint[:16]
    cache.mkdir(exist_ok=True)
    manifest = []
    for split, name in shards:
        # The authors publish the password in their usage instructions. Stream
        # only recognized evaluation shards; no raw test documents are exported.
        with subprocess.Popen(["unzip", "-P", "mind2web", "-p", archive, name], stdout=subprocess.PIPE) as proc:
            for task in ijson.items(proc.stdout, "item"):
                key = digest(task["annotation_id"])
                assert len(task["actions"]) == len(task["action_reprs"])
                manifest.append({"key": key, "split": split, "site": task["website"], "domain": task["domain"],
                                 "goal": digest(normalize_goal(task["confirmed_task"])),
                                 "actions": [digest(s["action_uid"]) for s in task["actions"]]})
                output = cache / (key + ".json.gz")
                if not output.exists():
                    write_zip(output, {"goal": tokens(task["confirmed_task"], 100),
                        "steps": [prepare_step(s, key, i) for i, s in enumerate(task["actions"])],
                        "history": [action_description(s) for s in task["action_reprs"]]})
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to read official shard {name}")
        print(f"Prepared {split}, {len(manifest)} official tasks read", flush=True)
    actual = {split: sum(r["split"] == split for r in manifest) for split in SPLITS}
    if actual != SPLITS or len({r["key"] for r in manifest}) != sum(actual.values()):
        raise ValueError(f"Unexpected official evaluation manifest {actual}")
    (cache / "manifest.json").write_text(json.dumps(sorted(manifest, key=lambda r:r["key"]), separators=(",", ":")))
    (DIRECTORY / "prepared").write_text(cache.name)


if __name__ == "__main__":
    prepare()
