"""Join published outcomes and blinded readings to prepare the compact replay inputs."""

import json
from pathlib import Path

import analyze
import plos
import semeval
import transfer

if __name__ == "__main__":
    analyze.load(False)
    analyze.load(True)
    plos.prepare()
    transfer.prepare()
    saved = {"a-en": semeval.pack("a-en"), "b1": semeval.pack("b1")}
    saved["b2"] = semeval.pack("b2", len(saved["b1"]["items"]))
    Path("sem_data.json").write_text(json.dumps(saved))
