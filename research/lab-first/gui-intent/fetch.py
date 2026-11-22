"""Fetch public inputs at pinned revisions, or verify local copies."""

import argparse
import hashlib
import os
import subprocess

from prepare import CACHE, SOURCE

COMMIT = "ec777f9d81d662c0df8b75c1aba9e381680f1e77"
BASE = (
    "https://raw.githubusercontent.com/llm-platform-security/ai-agent-permissions/"
    + COMMIT
    + "/"
)
FILES = {
    "data/user_study.json": "1805a4b9a4d0eb8f7795efc0b23ca2c75891748a5d871ae2cf9f4932465f1acf",
    "queries.json": "f259cf6ce1674c25e5786c6d0324fc9b059fa053b25cf31ce9d0950e7b743732",
    "website.pdf": "02e7b02fea46fe796dcc0e43de2c7b8de522f504a799de98cc2376b17fb69129",
}
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def fetch(check):
    for name, h in FILES.items():
        path = SOURCE / name
        if not path.exists() and not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = subprocess.check_output(
                ["curl", "-fsSL", "--retry", "2", BASE + name]
            )
            assert hashlib.sha256(data).hexdigest() == h
            path.write_bytes(data)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == h
    print("Verified both source data files and the participant interface.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    opts = ap.add_mutually_exclusive_group()
    opts.add_argument("--check", action="store_true")
    opts.add_argument("--model", action="store_true")
    args = ap.parse_args()
    fetch(args.check)
    if args.model:
        os.environ["HF_HOME"] = str(CACHE / "hf")
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL, revision=REVISION, local_dir=CACHE / "qwen", token=False
        )
