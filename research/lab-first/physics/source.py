"""Stage pinned public release files for optional full local replication."""

import argparse
import shutil
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import snapshot_download

DATASET = "Rapidata/image-to-video-physics-human-feedback-benchmark"
DATA_REV = "d2be9313e672b83e37bcf73c76f23510cce0b879"
WM_REV = "b5eac8703e3efdc1547fbb6ddfbeb133dc0bdee5"
KLING_REV = "4f26600130683e6f1de9f5d463887f28e8ef995c"
QWEN_REV = "1860c46f12b7449d0f5b426a7474ab715342bc65"
ALIGN_CODE = "219ab9db64c045e5181a2202d11f686439351292"
PE_REV = "a6046680086f67d1f24d4b465a240de0578dfc0b"
PE_CODE = "3e352cca660658d4b5c90f42a7808b11469e4c66"
PROBE_REV = "ae47db51784d5c5d11d5757db1887aef0b593c2c"
PROBE_CODE = "f2457b78e5169d695ec2d6c3acc9f4d7ef37cd3a"


def fetch(repo, rev, pattern, dst, kind="model"):
    snapshot_download(
        repo_id=repo,
        revision=rev,
        allow_patterns=pattern,
        local_dir=dst,
        repo_type=kind,
    )


def source(repo, rev, name, folder):
    path = Path(folder) / name
    url = f"https://raw.githubusercontent.com/{repo}/{rev}/{name}"
    path.parent.mkdir(exist_ok=True, parents=True)
    with urlopen(url, timeout=60) as r:
        path.write_bytes(r.read())


def get(kind):
    if kind == "data":
        fetch(DATASET, DATA_REV, "data/*.parquet", ".", kind="dataset")
    elif kind == "wm":
        fetch(
            "facebook/vjepa2-vith-fpc64-256",
            WM_REV,
            ["config.json", "model.safetensors"],
            "jepah",
        )
    elif kind == "kling":
        dest = Path("model")
        opt = dest / "checkpoint-11352"
        fetch("KlingTeam/VideoReward", KLING_REV, "checkpoint-11352/**", dest)
        if not (dest / "weights.pth").exists():
            (dest / "weights.pth").symlink_to("checkpoint-11352/model.pth")
        for item in (opt / "tokenizer").iterdir():
            shutil.copy2(item, dest)
        fetch(
            "Qwen/Qwen2-VL-2B-Instruct",
            QWEN_REV,
            ["config.json", "preprocessor_config.json", "chat_template.json"],
            dest,
        )
        for name in ["trainer.py", "prompt_template.py"]:
            source("KlingAIResearch/VideoAlign", ALIGN_CODE, name, "VideoAlign-main")
    elif kind == "probe":
        fetch("facebook/PE-Core-G14-448", PE_REV, "PE-Core-G14-448.pt", "pe")
        fetch(
            "vinesmsuic/PhyProbe",
            PROBE_REV,
            "pecore_paper.pt",
            "PhyProbe-main/phyprobe/weights",
        )
        for name in ["pe.py", "config.py", "rope.py"]:
            source(
                "facebookresearch/perception_models",
                PE_CODE,
                "core/vision_encoder/" + name,
                "perception",
            )
        source(
            "vinesmsuic/PhyProbe",
            PROBE_CODE,
            "phyprobe/_preprocess.py",
            "PhyProbe-main",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["data", "wm", "kling", "probe"])
    get(parser.parse_args().stage)
