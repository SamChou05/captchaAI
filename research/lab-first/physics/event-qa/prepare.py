"""Prepare the fixed 32-prompt outcome subset with individual ratings."""

import json
from collections import defaultdict
from pathlib import Path

from ground_data import obtain

MODELS = ["veo-3.1", "wan2.2-i2v-a14b", "ltx-2.3-22b-dev", "cosmos-predict2.5-14b"]


def prepare():
    questions = json.loads(Path("questions.json").read_text())
    prompts = {
        r["id"]: r for r in json.loads(Path("prompts/phyground.json").read_text())
    }
    votes = defaultdict(dict)
    files = sorted(Path("annotations").glob("annotator_*.json"))
    assert len(files) == 352
    for path in files:
        ann = json.loads(path.read_text())
        ident = ann["annotator_id"].split("_")[-1]
        for r in ann["annotations"]:
            p = r["prompt_id"]
            g = r["model"]
            if str(p) not in questions or g not in MODELS:
                continue
            assert ident not in votes[p, g]
            votes[p, g][ident] = r["scores"]["general"]
    manifest = []
    for i, q in questions.items():
        prompt = prompts[int(i)]
        for g in MODELS:
            if g == "ltx-2.3-22b-dev":
                folder = g + "-one-stage"
            else:
                folder = g
            video = "videos/" + folder + "/" + prompt["id_stem"] + ".mp4"
            manifest.append(
                {
                    "id": f"{i}-{g}",
                    "prompt_id": int(i),
                    "prompt": prompt["prompt"],
                    "question": q,
                    "model": g,
                    "video": video,
                    "votes": votes[(int(i), g)],
                }
            )
    Path("manifest.json").write_text(json.dumps(manifest))
    obtain([r["video"] for r in manifest])


if __name__ == "__main__":
    prepare()
