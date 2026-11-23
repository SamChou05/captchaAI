"""Extract candidate features uniformly from the official pre-action DOM."""
import argparse
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
import unicodedata
from time import sleep

import ijson
from lxml import etree

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"
WORD = re.compile(r"[a-z]+|\d+", re.ASCII)


def digest(s):
    return sha256(s.encode()).hexdigest()


def words(text):
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return WORD.findall(plain)


def normalize_goal(text):
    return " ".join("#" if w.isdigit() else w for w in words(text))


def tokens(text, limit):
    return " ".join(words(text)[:limit])


def attr_text(node):
    return " ".join(node.get(name) or "" for name in ("aria_label", "aria-label", "placeholder", "title", "alt"))


def node_fields(node, n, total):
    if node is None:
        return ["", "", "", "", "", "", 0.5]
    own = tokens(attr_text(node), 24)
    # The cleaned pre-action DOM inserts <text> nodes for readable text.
    text = tokens(" ".join(islice(node.itertext(), 40)), 32)
    parent = node.getparent()
    context = tokens(attr_text(parent), 12) if parent is not None else ""
    if parent is not None:
        # A parent's direct text often serves as the adjacent control label.
        context += " " + tokens(" ".join((s.text or "") for s in parent if s.tag == "text"), 12)
    return [str(node.tag).lower(), node.get("role", "").lower(), node.get("type", "").lower(),
            own, text, context.strip(), round(n / max(total, 1), 4)]


def prepare_step(step, task_key, idx):
    # Candidate records are used only for universe membership and grading. Do
    # not read target-only fields, service attributes, backend IDs as features,
    # or the separate candidate-generation model's scores.
    pos = {str(x["backend_node_id"]) for x in step["pos_candidates"]}
    neg = {str(x["backend_node_id"]) for x in step["neg_candidates"]}
    ids = pos | neg
    ordered = sorted(ids, key=lambda uid: digest(f"candidate-order/{task_key}/{idx}/{uid}"))
    tree = etree.fromstring(step["cleaned_html"].encode(), etree.XMLParser(recover=True, huge_tree=True))
    nodes = {}
    total = 0
    if tree is not None:
        for total, node in enumerate(tree.iter(), 1):
            ident = node.get("backend_node_id")
            if ident in ids:
                nodes[ident] = (total, node)
    candidates = []
    missing = 0
    for ident in ordered:
        n, node = nodes.get(ident, (0, None))
        missing += node is None
        candidates.append(node_fields(node, n, total))
    return {"c": candidates, "p": [i for i, ident in enumerate(ordered) if ident in pos],
            "missing_nodes": missing}


def action_description(text):
    # This is stored as an observed event and exposed to a predictor strictly
    # after its step. It must never be passed as a current-step feature.
    element, _, operation = text.rpartition(" -> ")
    op, _, value = operation.partition(":")
    role = re.match(r"^\[([^\]]+)\]\s*", element)
    label = element[role.end():] if role else element
    return [op.upper().strip(), role.group(1).lower() if role else "", tokens(label + " " + value, 36)]


def write_zip(path, data):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", compresslevel=1) as out:
        json.dump(data, out, separators=(",", ":"))
    tmp.replace(path)


def prepare(wait=False):
    directory = LOCAL / "tasks"
    directory.mkdir(parents=True, exist_ok=True)
    # A code change invalidates resumable derived records, even on partial runs.
    fingerprint = digest(Path(__file__).read_text() + (LOCAL / "raw/sources.json").read_text())
    directory = directory / fingerprint[:16]
    directory.mkdir(exist_ok=True)
    manifest = []
    pending = set(range(11))
    while pending:
        available = sorted(i for i in pending if (LOCAL / f"raw/train_{i}.json").is_file())
        if not available:
            if not wait:
                raise FileNotFoundError("Training shards missing; complete fetch.py first")
            sleep(3)
            continue
        part = available[0]
        pending.remove(part)
        with (LOCAL / f"raw/train_{part}.json").open("rb") as inp:
            for task in ijson.items(inp, "item"):
                key = digest(task["annotation_id"])
                assert len(task["actions"]) == len(task["action_reprs"])
                info = {"key": key, "site": task["website"], "domain": task["domain"],
                        "goal": digest(normalize_goal(task["confirmed_task"])),
                        "actions": [digest(s["action_uid"]) for s in task["actions"]]}
                manifest.append(info)
                output = directory / (key + ".json.gz")
                if not output.exists():
                    rows = [prepare_step(s, key, i) for i, s in enumerate(task["actions"])]
                    history = [action_description(text) for text in task["action_reprs"]]
                    write_zip(output, {"goal": tokens(task["confirmed_task"], 100), "steps": rows, "history": history})
        print(f"Prepared shard {part}: {len(manifest)} tasks", flush=True)
    assert len(manifest) == 1009
    (directory / "manifest.json").write_text(json.dumps(sorted(manifest, key=lambda r: r["key"]), separators=(",", ":")))
    (LOCAL / "prepared").write_text(directory.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true', help='process verified shards as fetch.py downloads them')
    prepare(parser.parse_args().wait)
