"""Download the six upstream CoGen files needed for the analyses."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "f51e7997e44d5bcf13b69153ba8b11f3e2717c16"
URL = f"https://huggingface.co/datasets/lil-lab/cogen/resolve/{REVISION}/"
DIGESTS = {
    "continual_learning/cl_r3_full_all.json": "706a3d87c9a7a867e74c6a57e8d9e9c41673ab6ba89898271d567883f60d529d",
    "continual_learning/cl_r4_full_all.json": "016196bf65fff2cfe0fc70a56f92f6ecf17aeb3b8a76df2d8f00f5cc00ba625d",
    "interaction/r1_human_model_interactions.json": "1c0bc4d65e50cbc087cdbec07093292d10fb13d56563e03a4ac12f113ae42011",
    "interaction/r2_human_model_interactions.json": "1e4094789f34e61c170af0aec0aa4dc0b53e5a5f3a485f653af04b0113689423",
    "interaction/r3_human_model_interactions.json": "8d72cdff48de094dd5e6dd046cfc9118fa6e706d85e90e6c8389dafeeafbea97",
    "interaction/r4_human_model_interactions.json": "df863c6751313b186a77b703bf4e289112757f39055fa8bf027b2d5864860a06",
}


def download(path):
    for name, checksum in DIGESTS.items():
        dest = path / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == checksum:
            continue
        with urlopen(URL + name, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError(f"Unexpected checksum for {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    args = ap.parse_args()
    download(args.data)
