"""Audit source joins and construct clean or broad rule sets."""

import csv
import hashlib
import itertools
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from select_cohort import STATUS, generator, parse, read

SCORES = Path(
    os.environ.get(
        "VIDEOPHY_SCORES", "/private/tmp/lab-first/physical-rule/specialist/scores.csv"
    )
)


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load():
    auto = {r["video_url"]: r for r in csv.DictReader(SCORES.open())}
    assert len(auto) == 3397
    sides = []
    train = set()
    panel = set(
        r["caption"]
        for r in map(json.loads, open("../manifest.jsonl"))
        if r["split"] == "test"
    )
    for split in ("train", "test"):
        lines = read(split)
        records = []
        for i, r in enumerate(lines):
            labels = sorted(
                (text, status)
                for k, status in STATUS.items()
                for text in parse(r[k])
                if isinstance(text, str) and text.strip()
            )
            texts = {t for t, y in labels}
            meta = set(parse(r["metadata_rules"]))
            clean = len(texts) == len(labels) > 0
            pc = int(r["pc"])
            sa = int(r["sa"])
            cap = r["caption"]
            record = dict(
                row=i,
                id=h(r["video_url"])[:12],
                caption=cap,
                group=h(cap)[:12],
                generator=generator(r),
                pc=pc,
                sa=sa,
                rule=[k for k, y in labels],
                labels=[y for k, y in labels],
                matched=len(texts & meta),
                valid=clean,
                full=clean and len(texts) == 3,
                strict=clean and len(texts) == 3 and texts <= meta,
                fold=int(h("vp2-corpus:4726:" + cap), 16) % 5,
                panel=cap in panel,
            )
            if split == "test":
                pred = auto.pop(r["video_url"])
                assert (
                    pred["model_name"] == record["generator"]
                    and float(pred["pc"]) == pc
                    and float(pred["sa"]) == sa
                )
                record.update(
                    pc_pred=float(pred["pc_pred"]),
                    sa_pred=float(pred["sa_pred"]),
                    caption_match=normalize(cap) == normalize(pred["caption"]),
                )
                assert cap not in train
            else:
                train.add(cap)
            records.append(record)
        sides.append(records)
    assert not auto
    return sides


def tab(z):
    return dict(
        clips=len(z),
        prompts=len(set(v["caption"] for v in z)),
        rules=Counter(x for r in z for x in r["labels"]),
        cardinality=Counter(len(v["labels"]) for v in z),
        generator=Counter(v["generator"] for v in z),
        pc=Counter(r["pc"] for r in z),
        sa=Counter(r["sa"] for r in z),
    )


def pairs(rows, order=False, ties=False):
    indices = defaultdict(list)
    for i, r in enumerate(rows):
        indices[r["caption"]].append(i)
    result = []
    for ids in indices.values():
        for a, b in itertools.combinations(ids, 2):
            if rows[a]["generator"] == rows[b]["generator"]:
                continue
            if not ties and rows[a]["pc"] == rows[b]["pc"]:
                continue
            result.append((a, b))
            if order:
                result.append((b, a))
    return np.array(result).T


def audit(sides):
    result = {}
    for split, rows in zip(["train", "test"], sides):
        out = {
            c: tab([r for r in rows if c == "all" or r[c]])
            for c in ["all", "valid", "full", "strict"]
        }
        out["metadata_overlap_by_generator"] = {
            n: Counter(r["matched"] for r in rows if r["generator"] == n)
            for n in sorted({r["generator"] for r in rows})
        }
        if split == "test":
            out["all"]["mismatched_caption_normalized"] = sum(
                not r["caption_match"] for r in rows
            )
            out["all"]["auto_pc"] = Counter(r["pc_pred"] for r in rows)
            out["all"]["auto_sa"] = Counter(r["sa_pred"] for r in rows)
            for c in ("all", "valid", "full", "strict"):
                rs = [r for r in rows if c == "all" or r[c]]
                a, b = pairs(rs, ties=True)
                out[c]["gaps"] = Counter(
                    abs(rs[x]["pc"] - rs[y]["pc"]) for x, y in zip(a, b)
                )
        result[split] = out
    return result
