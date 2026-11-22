import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


def digest(value):
    return hashlib.sha256(("missed-word-v1|" + value).encode()).hexdigest()


def main():
    wanted = set(Path("prompts.txt").read_text().splitlines())
    prompts = defaultdict(lambda: defaultdict(list))
    for row in json.loads(Path("train.json").read_text()):
        text = row["prompt"]
        if text not in wanted:
            continue
        tokens = re.findall("[A-Za-z0-9']+", text.lower())
        labels = list(row["element_score"])
        names = {k: k.rsplit("(", 1)[0].strip().lower() for k in labels}
        if (
            len(tokens) > 12
            or not 3 <= len(names) <= 6
            or any(tokens.count(n) != 1 for n in names.values())
        ):
            continue
        ordered = tuple(sorted(labels, key=lambda k: tokens.index(names[k])))
        generator = row["img_path"].split("/")[0]
        prompts[text][(generator, ordered)].append(row)
    manifest, reference = [], []
    for text in sorted(prompts, key=digest):
        options = prompts[text]
        repeated = [x for x in options if len(options[x]) >= 2]
        for generator, labels in sorted(
            repeated, key=lambda key: digest(text + "|" + key[0])
        )[:2]:
            words = [k.rsplit("(", 1)[0].strip().lower() for k in labels]
            assert len(words) == len(set(words))
            entries = options[generator, labels]
            for row in sorted(entries, key=lambda x: digest(x["img_path"]))[:2]:
                iid = digest(row["img_path"])[:16]
                metadata = {
                    "id": iid,
                    "prompt": text,
                    "words": words,
                    "path": row["img_path"],
                    "categories": [
                        k.rsplit("(", 1)[-1].rstrip(")").lower() for k in labels
                    ],
                }
                manifest.append(metadata)
                values = list(
                    zip(*(row["element_score"][k] for k in labels), strict=True)
                )
                assert len(values) == len(row["total_score"])
                reference.append(
                    {"id": iid, "rater_bits": values, "ratings": row["total_score"]}
                )
    for file, rows in [("manifest.jsonl", manifest), ("votes.jsonl", reference)]:
        Path(file).write_text("".join(json.dumps(v) + "\n" for v in rows))
    print(len({x["prompt"] for x in manifest}), len(manifest), len(manifest) // 2)


if __name__ == "__main__":
    main()
