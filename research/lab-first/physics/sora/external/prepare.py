"""Verify Sora identities and export anonymous counts for the external outcomes."""

import collections
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import requests
from scipy.stats import spearmanr

PINS = {
    "style": (
        "sora-video-generation-style-likert-scoring",
        "2279930d6653376c0800ffd2239cc73d333ba3da",
    ),
    "alignment": (
        "sora-video-generation-alignment-likert-scoring",
        "3c93346cf1ec92bf0875c04b2ec130123e824a48",
    ),
    "physics": (
        "sora-video-generation-physics-likert-scoring",
        "dc26897e19db6f91ba87afc572680381765a42d3",
    ),
    "time": (
        "sora-video-generation-time-flow",
        "616009b99b8203aa21c80d54b0976aed8db3bc0d",
    ),
    "aligned": (
        "sora-video-generation-aligned-words",
        "aa11c1e199b7a7b067920a52deadcb55722adc7a",
    ),
    "rich": (
        "text-2-video-Rich-Human-Feedback",
        "36c4a5925f6f3f3cbebf0d84e8238ed816873d1b",
    ),
    "pairs": (
        "text-to-video-human-preferences-823k",
        "0bead99bda127232c0d1b07247cd17d878fce442",
    ),
}
APPEAL = ["Strongly Dislike", "Dislike", "Neutral", "Like", "Strongly Like"]
SPEED = ["Time passes slow", "Time passes normal", "Time passes fast"]


def load(url, filename):
    p = Path(filename)
    if not p.exists():
        r = requests.get(url, timeout=45)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def dataset(tag):
    name, rev = PINS[tag]
    base = f"https://huggingface.co/datasets/Rapidata/{name}/resolve/{rev}/"
    file = (
        "data/pairs/train.parquet"
        if tag == "pairs"
        else "data/train-00000-of-00001.parquet"
    )
    rows = pq.read_table(load(base + file, tag + ".parquet")).to_pylist()
    if tag == "pairs":
        return rows, {}
    key = "filename" if tag == "rich" else "FileName"
    by_name = {r[key]: r for r in rows}
    assert len(by_name) == len(rows)
    tree = f"https://huggingface.co/api/datasets/Rapidata/{name}/tree/{rev}?recursive=true&limit=1000"
    info = json.loads(load(tree, tag + "-tree.json").read_text())
    hashes = {
        Path(r["path"]).name: r["lfs"]["oid"]
        for r in info
        if r["path"].endswith(".mp4")
    }
    return by_name, hashes


def hist(tag, row):
    values = [v["selectedCategory"] for v in row["DetailedResults"]]
    if tag in ("style", "time"):
        choices = APPEAL if tag == "style" else SPEED
        assert set(values).issubset(choices)
        return [values.count(x) for x in choices]
    scores = [6 - int(v[0]) for v in values]
    assert set(scores).issubset(range(1, 6))
    return [scores.count(i) for i in range(1, 6)]


def main(data):
    releases = {tag: dataset(tag) for tag in PINS}
    source, hashes = releases["physics"]
    assert len(source) == 198
    audit = {}
    for tag in ["alignment", "style", "time", "aligned"]:
        rows, other = releases[tag]
        assert set(rows) <= set(source)
        assert all(r["Prompt"] == source[name]["Prompt"] for name, r in rows.items())
        audit[tag] = {
            "matched_filename_and_prompt": len(rows),
            "matched_preview_url": sum(
                source[n]["Video"] == r["Video"] for n, r in rows.items()
            ),
            "mp4_hash_matches": sum(hashes[n] == sha for n, sha in other.items()),
            "hash_disagreements": sorted(
                n for n, sha in other.items() if hashes[n] != sha
            ),
        }
    clicks = [
        len(r["selectedWords"])
        for row in releases["aligned"][0].values()
        for r in row["DetailedResults"]
    ]
    audit["aligned"].update(
        responses=len(clicks), single_word=clicks.count(1), zero_words=clicks.count(0)
    )
    pairs = releases["pairs"][0]
    prompts = {str(r["prompt"]).strip().casefold() for r in pairs}
    files = {r[k] for r in pairs for k in ["chosen_file", "rejected_file"]}
    audit["pairs"] = {
        "rows": len(pairs),
        "prompts": len(prompts),
        "shared_prompts": len(
            prompts & {r["Prompt"].strip().casefold() for r in source.values()}
        ),
        "shared_filenames": len(files & set(source)),
    }
    manifest = [
        row
        for row in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())
        if row["id"] not in ("147", "150")
    ]
    counts = {
        row["id"]: row["counts"]
        for row in map(json.loads, (data / "counts.jsonl").read_text().splitlines())
    }
    assert len(manifest) == len({r["sha256"] for r in manifest}) == 180
    weighted = collections.defaultdict(list)
    totals = collections.Counter()
    with open("outcomes.jsonl", "w") as f:
        for item in manifest:
            name = item["url"].split("/")[-1]
            assert item["prompt"] == source[name]["Prompt"]
            assert item["sha256"] == hashes[name] == releases["alignment"][1][name]
            assert (
                hashlib.sha256((data / item["path"]).read_bytes()).hexdigest()
                == item["sha256"]
            )
            rich = releases["rich"][0][name]
            assert rich["video"] == source[name]["Video"]
            rec = {
                "id": item["id"],
                "sha256": item["sha256"],
                "category": rich["category"] or "unknown",
            }
            for tag in ["physics", "alignment", "style", "time"]:
                row = releases[tag][0][name]
                assert row["Video"] == source[name]["Video"]
                if tag == "style" and releases["style"][1][name] != hashes[name]:
                    rec[tag] = None
                    continue
                if tag != "time":
                    assert abs(row["LikertScore"] - rich["likert_score_" + tag]) < 1e-5
                if tag in ("alignment", "style"):
                    value = (
                        row["LikertScore"] if tag == "style" else 6 - row["LikertScore"]
                    )
                    weighted[tag].append((6 - source[name]["LikertScore"], value))
                rec[tag] = hist(tag, row)
                totals[tag] += sum(rec[tag])
            assert counts[item["id"]] == rec["physics"]
            print(json.dumps(rec), file=f)
    audit["weighted_physics_rho"] = {
        k: float(spearmanr(*zip(*v, strict=True)).statistic)
        for k, v in weighted.items()
    }
    audit["strict_vote_totals"] = dict(totals)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
