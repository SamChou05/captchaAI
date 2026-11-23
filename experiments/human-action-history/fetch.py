"""Download only the pinned official Mind2Web training shards and verify LFS hashes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "17ece8eb89862368edc0cc806acee6fca5163474"
URL = "https://huggingface.co/datasets/osunlp/Mind2Web"
LOCAL = ROOT / ".local/raw"


def fetch(row):
    local = LOCAL / Path(row["path"]).name
    if not local.exists():
        tmp = local.with_suffix(".part")
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "-L", "--retry", "4",
                        "--retry-all-errors", "-o", str(tmp), f"{URL}/resolve/{REVISION}/{row['path']}"], check=True)
    else:
        tmp = local
    with tmp.open("rb") as f:
        if tmp.stat().st_size != row["size"] or file_digest(f, "sha256").hexdigest() != row["lfs"]["oid"]:
            raise ValueError(f"Integrity error for {local.name}")
    if tmp != local:
        tmp.replace(local)
    print(local.name, row["size"], flush=True)


if __name__ == "__main__":
    LOCAL.mkdir(parents=True, exist_ok=True)
    endpoint = f"https://huggingface.co/api/datasets/osunlp/Mind2Web/tree/{REVISION}/data/train?expand=true&limit=20"
    with urlopen(endpoint) as response:
        files = json.load(response)
    assert {r["path"] for r in files} == {f"data/train/train_{i}.json" for i in range(11)}
    (LOCAL / "sources.json").write_text(json.dumps({r["path"]: r["lfs"]["oid"] for r in files}, sort_keys=True))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, sorted(files, key=lambda row: row["size"])))
