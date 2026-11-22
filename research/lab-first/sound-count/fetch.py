"""Retrieve only the selected public generated waveforms via HTTP ranges."""

import csv
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from remotezip import RemoteZip

REVISION = "05935d968f7c4029b8a235b82425c4d2919faf69"
BASE = f"https://raw.githubusercontent.com/sarulab-speech/RELATE/{REVISION}/scores"
URL = "https://sarulab.sakura.ne.jp/kanamori/RELATE_open_dataset/RELATE_wave.zip"


def retrieve(batch):
    with requests.Session() as session:
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
        with RemoteZip(
            URL, initial_buffer_size=2**21, session=session, timeout=40
        ) as archive:
            for name, digest in batch:
                path = Path("wav" + name)
                if (
                    not path.exists()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != digest
                ):
                    data = archive.read(path.as_posix())
                    assert hashlib.sha256(data).hexdigest() == digest
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)


if __name__ == "__main__":
    for task in ["IS", "OS", "REL"]:
        path = Path(task + ".csv")
        if not path.exists():
            response = requests.get(f"{BASE}/{path}", timeout=40)
            response.raise_for_status()
            path.write_bytes(response.content)
    if not Path("behavior.zip").exists():
        url = (
            "https://gin.g-node.org/TimRohe/TemporalDynamicsMultisensoryCausalInference"
            "/raw/master/Behavioral%20data.zip"
        )
        response = requests.get(url, timeout=40)
        response.raise_for_status()
        Path("behavior.zip").write_bytes(response.content)
    if "--audio" not in sys.argv:
        sys.exit()
    with open("clips.csv") as f:
        names = [(r["wavname"], r["sha256"]) for r in csv.DictReader(f)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(retrieve, [names[i::4] for i in range(4)]))
