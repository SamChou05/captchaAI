"""Fetch original numeric input releases for the optional source rebuild."""

import subprocess
from pathlib import Path

CPS = "https://raw.githubusercontent.com/Human-Centric-Machine-Learning/counterfactual-prediction-sets/b1a3b0481a02d772c4ca6f4d1c5ec61c0fcd1c50/"
HISTORY = "https://raw.githubusercontent.com/zhaobin-li/hai-metasens/ceb7dc176b43685f2e2daef8ffe7b2352f87d88d/Figures/data/"
FILES = {
    "lenient.csv": CPS + "study_data/predictions_lenient.csv",
    "sorted.csv": CPS + "models/noise110/vgg19_epoch10_preds_sorted.csv",
    "model.csv": CPS + "models/noise110/vgg19_epoch10_preds.csv",
    "mapping.json": CPS + "models/label_to_int_mapping.json",
    "epoch10.csv": HISTORY + "hai_epoch10_model_preds_max_normalized.csv",
    "human.csv": HISTORY + "human_only_classification_6per_img_preprocessed.csv",
}


def fetch(name, url):
    dest = Path(name)
    if dest.is_file():
        return
    stage = dest.with_suffix(".tmp")
    subprocess.run(
        ["curl", "--retry", "2", "--max-time", "120", "-fsSL", url, "-o", str(stage)],
        check=True,
    )
    stage.replace(dest)


if __name__ == "__main__":
    for path, url in FILES.items():
        fetch(path, url)
