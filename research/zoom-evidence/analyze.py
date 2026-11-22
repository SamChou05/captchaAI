"""Score the recorded four-arm zoom comparison, resampling whole photographs."""

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
RUBRIC_SHA = "aa71715481408eb16c7cc61ad61191328c26354699e00ae6410e380cedc8080c"
ARMS = ("overview", "human", "swapped", "codex")
PAIRS = (
    ("human", "codex"),
    ("human", "swapped"),
    ("human", "overview"),
    ("codex", "overview"),
    ("swapped", "overview"),
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split()).strip("“”\"'‘’ .!?")


def correct(answer, rule):
    """Apply the original frozen whole-response rule."""
    text = normalize(answer)
    if rule["kind"] == "price":
        amount = re.fullmatch(
            r"(?:¥\s*|(?:rmb|cny)\s*)?(\d+(?:\.\d+)?)(?:\s*(?:yuan|rmb|cny|元))?",
            text,
        )
        return amount is not None and Decimal(amount[1]) == Decimal(rule["accepted"][0])
    if rule["kind"] == "plate":
        text = re.sub(r"[\s-]+", "", text)
    if rule["kind"] == "time":
        text = text.removeprefix("0")
    return text in [normalize(value) for value in rule["accepted"]]


def read_items(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    indexed = {r["item_id"]: r for r in rows}
    if len(rows) != len(indexed) or len(rows) != 48:
        raise ValueError(f"Expected 48 unique items in {path}")
    return indexed


def load():
    items = read_items(HERE / "items.jsonl")
    path = HERE / "reader_rubric.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != RUBRIC_SHA:
        raise ValueError("Frozen rubric changed")
    rules = read_items(path)
    if items.keys() != rules.keys():
        raise ValueError("Mismatched rubric IDs")
    scenes = defaultdict(list)
    for uid, item in items.items():
        scenes[item["scene"]].append(uid)
    if len(scenes) != 24 or any(len(pair) != 2 for pair in scenes.values()):
        raise ValueError("Expected two questions per scene")
    if len({item["image_sha256"] for item in items.values()}) != 24:
        raise ValueError("Expected 24 distinct photographs")
    partner = {}
    for first, second in scenes.values():
        if items[first]["image_sha256"] != items[second]["image_sha256"]:
            raise ValueError("Scene contains different photographs")
        partner[first], partner[second] = second, first

    with (HERE / "responses.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 192 or len({r["packet_item_id"] for r in rows}) != len(rows):
        raise ValueError("Expected 192 unique packet IDs")
    cells = {uid: {} for uid in items}
    packets = defaultdict(list)
    for r in rows:
        cells[r["item_id"]][r["arm"]] = r
        packets[r["packet"]].append(r)
    if len(packets) != 8:
        raise ValueError("Expected eight packets")
    for packet, block in packets.items():
        scene_ids = {items[row["item_id"]]["scene"] for row in block}
        arms = Counter(row["arm"] for row in block)
        if scene_ids != scenes.keys() or sorted(arms.values()) != [12, 12]:
            raise ValueError(f"Invalid scene or arm balance in {packet}")
    for uid, block in cells.items():
        if set(block) != set(ARMS):
            raise ValueError(f"Incomplete arms for {uid}")
        for field in ("qwen_prompt_tokens", "qwen_guess_prompt_tokens"):
            if len({row[field] for row in block.values()}) != 1:
                raise ValueError(f"Unequal prompt budgets for {uid}")
        other = cells[partner[uid]]
        for a, b in (("human", "swapped"), ("overview", "overview")):
            if block[a]["composite_rgb_sha256"] != other[b]["composite_rgb_sha256"]:
                raise ValueError(f"Inconsistent paired images for {uid}")
    return items, rules, cells, partner


def coverage(box, target):
    x, y, right, bottom = target
    width = max(0, min(right, box[2]) - max(x, box[0]))
    height = max(0, min(bottom, box[3]) - max(y, box[1]))
    return width * height / ((right - x) * (bottom - y))


def covered_regions(items, partner):
    hits = {}
    for uid, item in items.items():
        boxes = {
            "human": item["human_crop"],
            "codex": item["codex_crop"],
            "swapped": items[partner[uid]]["human_crop"],
            "original_drag": item["first_zoom_box"],
        }
        hits[uid] = {
            arm: coverage(box, item["final_box"]) >= 0.9 for arm, box in boxes.items()
        }
    return hits


def scores(items, rules, cells, reader, aliases=False):
    result = {}
    for uid, arms in cells.items():
        extra = items[uid]["sensitivity_aliases"] if aliases else []
        result[uid] = {}
        for arm, row in arms.items():
            answer = row[reader]
            result[uid][arm] = correct(answer, rules[uid]) or normalize(answer) in extra
    return result


def report(label, items, values, pairs=PAIRS):
    """Resample eligible photos and retain all their questions and assigned arms."""
    scene_names = [items[uid]["scene"] for uid in values]
    scenes, groups = np.unique(scene_names, return_inverse=True)
    draws = np.random.default_rng(9131).integers(len(scenes), size=(20000, len(scenes)))
    denominators = np.bincount(groups)[draws].sum(axis=1)
    print(f"\n{label} ({len(values)} questions on {len(scenes)} photos)")
    counts = Counter()
    for row in values.values():
        counts.update(row)
    print(
        "  "
        + ", ".join(
            f"{arm}={counts[arm]}" for arm in (*ARMS, "original_drag") if arm in counts
        )
    )
    for a, b in pairs:
        diffs = np.array([int(row[a]) - int(row[b]) for row in values.values()])
        totals = np.bincount(groups, weights=diffs)
        bootstrap = 100 * totals[draws].sum(axis=1) / denominators
        lo, hi = np.percentile(bootstrap, [2.5, 97.5])
        wins, losses = np.sum(diffs > 0), np.sum(diffs < 0)
        print(
            f"  {a} − {b}: {100 * diffs.mean():+.2f} pp [{lo:+.2f}, {hi:+.2f}], {wins} wins / {losses} losses"
        )


def main():
    items, rules, cells, partner = load()
    times = [r["first_zoom_ms"] / 1000 for r in items.values()]
    print(f"Median first zoom completion {median(times):.2f} s")
    hits = covered_regions(items, partner)
    report("At least 90% of final box covered", items, hits, PAIRS[:2])
    for reader in ("codex_reader_answer", "qwen_answer", "qwen_guess_answer"):
        values = scores(items, rules, cells, reader)
        report(reader, items, values)
        literal = {
            uid: row for uid, row in values.items() if rules[uid]["literal_subset"]
        }
        report(reader + " / literal subset", items, literal)
        print("  Correct with human, missed with Codex:")
        for uid, row in values.items():
            if row["human"] and not row["codex"]:
                print(
                    "   ",
                    items[uid]["source_image"],
                    {a: cells[uid][a][reader] for a in ARMS},
                )
        if reader == "codex_reader_answer":
            extra = scores(items, rules, cells, reader, aliases=True)
            report(reader + " / exploratory aliases", items, extra)
            report(
                reader + " / remaining questions",
                items,
                {uid: row for uid, row in values.items() if uid not in literal},
            )
            print("  Correct by placement when both or only one covered the final box:")
            for human, codex in (
                (True, True),
                (True, False),
                (False, True),
                (False, False),
            ):
                selected = [
                    values[uid]
                    for uid, hit in hits.items()
                    if (hit["human"], hit["codex"]) == (human, codex)
                ]
                totals = {
                    a: sum(row[a] for row in selected) for a in ("human", "codex")
                }
                print(f"    human={human}, codex={codex}: {totals} of {len(selected)}")
            for second in ("human", "swapped"):
                union = sum(r["codex"] or r[second] for r in values.values())
                print(f"  Hindsight union of codex and {second}: {union}/{len(values)}")


if __name__ == "__main__":
    main()
