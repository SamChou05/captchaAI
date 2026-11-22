import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "cache" / "weights"
DETR = "https://raw.githubusercontent.com/marcoschouten/hidden-objects/5f52f7e636d8ba5725f91da898cc4b92856b5ec7/distilled_model/"
LIB = "https://raw.githubusercontent.com/bcmi/libcom/32afffddf985e3c2832262d41960c8702b8c0fcb/libcom/opa_score/source/"
URLS = {
    "model.py": DETR + "model.py",
    "ho.pth": DETR + "checkpoints/placement_detr_ho.pth",
    "opa.pth": DETR + "checkpoints/placement_detr_opa.pth",
    "resnet50-11ad3fa6.pth": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "SimOPA.pth": "https://huggingface.co/BCMIZB/Libcom_pretrained_models/resolve/2aad2ae5bcd17054dfa6f40d6f58f3d3411f2e9c/SimOPA.pth",
    **{
        name: LIB + name
        for name in ["object_place_net.py", "resnet_4ch.py", "oblect_place_config.py"]
    },
}
URLS["SOPA.pth"] = URLS["SimOPA.pth"].replace("SimOPA", "SOPA")


def get(pair):
    name, url = pair
    target = WEIGHTS / name
    if not target.exists():
        for k in range(3):
            try:
                temp = target.with_suffix(".part")
                with requests.get(url, stream=True, timeout=(10, 70)) as r:
                    r.raise_for_status()
                    with temp.open("wb") as stream:
                        for chunk in r.iter_content(4 * 1024 * 1024):
                            stream.write(chunk)
                temp.replace(target)
                break
            except requests.RequestException:
                if k == 2:
                    raise
                time.sleep(1)
    print(name, target.stat().st_size, flush=True)
    return name, hashlib.sha256(target.read_bytes()).hexdigest()


def main():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(get, URLS.items()))
    fn = ROOT / "weights.json"
    if fn.exists():
        assert hashes == json.loads(fn.read_text())
    else:
        fn.write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
