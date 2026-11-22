"""Join published predictions and flag prior exposure in the specialist's train set."""

import ast
import collections
import csv
import json
import re
import sys
from pathlib import Path

import requests

TRAIN_URL = "https://huggingface.co/datasets/videophysics/videophy2_train/resolve/5c2a69593b39d28a77ef2b9dbf7acbd2b9f38f6c/videophy2_training.csv"
SCORES_URL = "https://huggingface.co/datasets/videophysics/videophy2_autoeval_scores/resolve/5d6fd05cd3d8f0a86a1da828bb44df6f42cf699c/videophy2_autoeval_scores.csv"
STATUS_COLUMNS = {
    "Y": "physics_rules_followed",
    "N": "physics_rules_unfollowed",
    "?": "physics_rules_cannot_be_determined",
}


def table(filename, url):
    path = Path(filename)
    if not path.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def normalize(value):
    return re.sub(r"\W+", "", value.casefold())


def main(manifest):
    subjects = [json.loads(x) for x in manifest.read_text().splitlines()]
    training = table("train.csv", TRAIN_URL)
    predictions = table("scores.csv", SCORES_URL)
    pc = {r["video_url"]: r for r in predictions}
    assert len(training) == 3343 and len(pc) == len(predictions) == 3397
    captions = {normalize(r["caption"]) for r in training}
    urls = {r["video_url"] for r in training}
    rule_counts = collections.defaultdict(collections.Counter)
    per_video = collections.defaultdict(set)
    for row in training:
        for label, column in STATUS_COLUMNS.items():
            s = row[column]
            if s == "[nan]":
                continue
            for rule in ast.literal_eval(s):
                if isinstance(rule, str):
                    rule_counts[rule][label] += 1
                    per_video[row["video_url"]].add(rule)
    with (
        open("exposure.jsonl", "w") as flagged,
        open("published_pc.jsonl", "w") as scores,
    ):
        for item in subjects:
            identity = {"id": item["id"], "split": item["split"]}
            rule = item["rule"]
            info = {
                **identity,
                "rule_seen": rule in rule_counts,
                "rule_train_counts": dict(rule_counts.get(rule, {})),
                "caption_seen": normalize(item["caption"]) in captions,
                "url_seen": item["url"] in urls,
                "url_rule_seen": rule in per_video.get(item["url"], ()),
                "generator_seen": item["generator"]
                in ("cogvideo", "cosmos", "hunyuan"),
            }
            print(json.dumps(info), file=flagged)
            if item["split"] == "test":
                orig = pc[item["url"]]
                assert normalize(orig["caption"]) == normalize(item["caption"])
                print(
                    json.dumps(
                        {
                            **identity,
                            "pc_pred": float(orig["pc_pred"]),
                            "sa_pred": float(orig["sa_pred"]),
                        }
                    ),
                    file=scores,
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
