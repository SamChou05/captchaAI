"""Build a standalone research pilot from the original local CoGen assets."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
SOURCE = Path("/private/tmp/lab-first/cogen")
SHAPES = Path("/private/tmp/lab-first/cogen-vision/.work/shapes")
OUTPUT = Path.home() / ".cache/captcha-research/paper-shapes"
POOL_DIGEST = "4f6fd21e601a215bf33a842a43388fb631cc15df9fd11196f2cd802c876e08ca"
RELEASE_DIGEST = "df863c6751313b186a77b703bf4e289112757f39055fa8bf027b2d5864860a06"
ART_DIGEST = "64336c5c398dbe6b76d0b62b650dce13a79a87ecf534c0e831a97443ec7197aa"


def quick_slots(ident, context, block):
    keep = set(block)
    assert 3 <= len(keep) <= 4 and keep <= set(context)
    if len(keep) == 3:

        def rank(name):
            return hashlib.sha256(f"paper-shapes/v1/{ident}/{name}".encode()).digest()

        keep.add(min(set(context) - keep, key=rank))
    return [j for j, name in enumerate(context) if name in keep]


def read_screens(source):
    raw = (source / "interaction/r4_human_model_interactions.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RELEASE_DIGEST
    original = {
        (r["game_id"], r["round_id"]): r
        for block in json.loads(raw).values()
        for r in block
    }
    entries = []
    blind = []
    with (HERE / "screens.tsv").open() as file:
        for key in csv.DictReader(file, delimiter="\t"):
            r = original[key["game_id"], key["round_id"]]
            ident = key["id"]
            context = r["listener_context"]
            quick = quick_slots(ident, context, r["similarity_block"])
            assert r["speaker"] == "full" and isinstance(r["listener"], int)
            assert len(context) == len(set(context)) == 10
            assert r["gt_target"] in r["similarity_block"]
            assert quick == list(map(int, key["quick_indices"].split(",")))
            entries.append(
                {
                    "id": ident,
                    "clue": r["chat"],
                    "context": context,
                    "target": context.index(r["gt_target"]),
                    "quick": quick,
                }
            )
            blind.append(
                {"id": ident, "utterance": r["chat"], "listener_context": context}
            )
    canonical = "".join(json.dumps(row) + "\n" for row in blind[:128]).encode()
    assert hashlib.sha256(canonical).hexdigest() == POOL_DIGEST
    if (source / "manifest.jsonl").exists():
        assert blind[:128] == [
            json.loads(s)
            for s in (source / "manifest.jsonl").read_text().splitlines()[:128]
        ]
    assert len(entries) == len({e["id"] for e in entries}) == 140
    return entries


def silhouettes(names, folder):
    result = {}
    digest = hashlib.sha256()
    for name in sorted(names):
        raw = (folder / (name + ".svg")).read_bytes()
        digest.update(raw)
        tree = ElementTree.fromstring(raw)
        svg = ElementTree.Element(
            "svg",
            {
                "viewBox": tree.attrib["viewBox"],
                "aria-hidden": "true",
                "fill": "#1c1c1c",
                "stroke": "#1c1c1c",
                "stroke-width": "2",
            },
        )
        for node in tree:
            if node.tag.rsplit("}", 1)[-1] == "polygon":
                attrs = {
                    k: node.attrib[k]
                    for k in ("points", "transform")
                    if k in node.attrib
                }
                ElementTree.SubElement(svg, "polygon", attrs)
        assert len(svg) > 0
        result[name] = ElementTree.tostring(svg, encoding="unicode")
    assert digest.hexdigest() == ART_DIGEST
    return result


def build(source, shapes, output):
    entries = read_screens(source)
    art = silhouettes({name for row in entries for name in row["context"]}, shapes)
    payload = {"study": entries[:128], "demo": entries[128:], "art": art}
    html = (HERE / "page.html").read_text()
    html = html.replace("/* STYLES */", (HERE / "style.css").read_text())
    html = html.replace("/* GAME */", (HERE / "game.js").read_text())
    for family in ("Sans", "Serif"):
        fonts = HERE / "fonts"
        data = base64.b64encode((fonts / (family + ".woff2")).read_bytes()).decode()
        html = html.replace("__" + family + "__", data)
        html += "\n<!--\n" + (fonts / (family + "-OFL.txt")).read_text() + "\n-->\n"
    script_data = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    html = html.replace("/* DATA */", script_data)
    output.mkdir(exist_ok=True, parents=True)
    (output / "index.html").write_text(html)
    (output / "study.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Paper Shapes study</title><meta http-equiv="refresh" content="0;url=index.html#study"><a href="index.html#study">Open study consent</a></html>\n'
    )
    print(
        f"{len(entries) - 128} demos, 128 study screens, {len(art)} verified silhouettes. Open {output / 'index.html'}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--shapes", type=Path, default=SHAPES)
    p.add_argument("--output", type=Path, default=OUTPUT)
    build(**vars(p.parse_args()))
