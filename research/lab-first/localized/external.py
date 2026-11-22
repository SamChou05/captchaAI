"""Fixed external test: first 32 hash-selected artifact-positive SDG items per generator."""

from pathlib import Path
from collections import defaultdict
import concurrent.futures, csv, hashlib, io, json, subprocess
from PIL import Image

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
EXT = WORK / "sdg"
URL = "https://huggingface.co/datasets/P1n3/SDG-30K/resolve/24102023f317bc4ec9f4aa7bdbc088efd3c2cc36/"


def digest(s):
    return hashlib.sha256(("localized-v1|" + s).encode()).hexdigest()


def key(s):
    return digest(" ".join(s.casefold().split()))


def main():
    prior = {
        r["prompt_hash"]
        for r in csv.DictReader(open(ROOT / "data/items.csv"))
        if r["split"] == "train"
    }
    groups = defaultdict(list)
    for row in map(json.loads, open(WORK / "sdgtest.jsonl")):
        if row["artifact_bboxes"] and key(row["caption"]) not in prior:
            groups[row["generator"]].append(row)
    for folder in ["images", "inputs"]:
        (EXT / folder).mkdir(exist_ok=True, parents=True)
    selected = []
    for name in sorted(groups):
        selected.extend(
            sorted(groups[name], key=lambda row: digest(row["filepath"]))[:32]
        )
    assert len(selected) == 128
    urls = json.load(open(WORK / "sdg.json"))
    choices = {f["rfilename"]: f.get("lfs", {}).get("sha256") for f in urls["siblings"]}

    def get(row):
        n = digest(row["filepath"])[:16]
        dest = EXT / "images" / (n + ".jpg")
        expected = choices[row["filepath"]]
        if not dest.exists():
            data = subprocess.check_output(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "70",
                    "--retry",
                    "2",
                    URL + row["filepath"],
                ]
            )
            assert hashlib.sha256(data).hexdigest() == expected
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            img.save(dest, quality=95)
        (EXT / "inputs" / (n + ".txt")).write_text(row["caption"])
        return dict(
            id=n,
            filename=row["filepath"],
            generator=row["generator"],
            prompt_hash=key(row["caption"]),
            file_sha256=expected,
            boxes=json.dumps([b["box_2d"] for b in row["artifact_bboxes"]]),
        )

    with concurrent.futures.ThreadPoolExecutor(6) as p:
        rows = list(p.map(get, selected))
    with open(ROOT / "data/sdg_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
