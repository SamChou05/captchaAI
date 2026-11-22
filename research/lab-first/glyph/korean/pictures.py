"""Extract only publicly illustrated glyphs and the independent font-edit corpus."""

import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source"
CACHE = ROOT / "cache"
AUTHOR = "Nasser Lim"
DATA = SRC / "gh/results"


def lines(rel):
    return [json.loads(s) for s in (DATA / rel).read_text().splitlines()]


def real():
    import pymupdf

    phase1 = [
        r for r in lines("audit/human_audit_pilot.jsonl") if r["annotator"] == AUTHOR
    ]
    # Cross-check that the GIF order matches the literal UI ordering.
    tm = json.loads((DATA / "template_match_full_eval.json").read_text())["mismatches"]
    wrong = {r["image_path"]: r["pred"] for r in tm}
    clova = {
        r["image_path"]: r["pred"]
        for r in json.loads((DATA / "clova_occ010_full_eval.json").read_text())
    }
    rows = lines("pilot/pilot_results_v2.jsonl")
    ok = [r for r in rows if r["route"] == "B" and r["jamo_valid"] == "VALID"]
    order = sorted(
        ok,
        key=lambda r: wrong.get(r["image_path"], r["target"]) == clova[r["image_path"]],
    )
    assert [r["image_path"] for r in order] == [r["image_path"] for r in phase1]
    gif = Image.open(SRC / "gh/docs/figures/human_review_demo.gif")
    for n, frame in enumerate([0, 28, 65, 90, 114, 160, 225, 251], 5):
        gif.seek(frame)
        im = gif.convert("L").crop((312, 94, 502, 284))
        obj = phase1[n - 1]
        yield (
            {
                "image_path": obj["image_path"],
                "source": "gif",
                "frame": frame,
                "display": n,
                "target": obj["target"],
            },
            im,
        )
    doc = pymupdf.open(SRC / "hf/docs/TECHNICAL_NOTE.pdf")
    figures = [
        (9, (11, 14, 244, 243), "c5d8d511c6fe6cc7"),
        (9, (300, 0, 560, 260), "fcf2912bb65b361e"),
        (19, (30, 0, 450, 420), "07baace06de0347c"),
    ]
    for ref, box, suffix in figures:
        item = next(r for r in rows if suffix in r["image_path"])
        im = Image.open(io.BytesIO(doc.extract_image(ref)["image"])).convert("L")
        yield (
            {
                "image_path": item["image_path"],
                "source": "pdf",
                "target": item["target"],
            },
            im.crop(box),
        )


def synth():
    import pyarrow.parquet as pq

    file = next((SRC / "hf/data/synthetic_malformed").glob("*.parquet"))
    for i, row in enumerate(pq.read_table(file).to_pylist()):
        im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
        yield (
            {
                "source": "synthetic",
                "index": i,
                "target": row["char"],
                "font": row["font_name"],
                "kind": row["kind"],
                "severity": row["severity"],
            },
            im,
        )


def normalize(im):
    arr = np.asarray(im)
    y, x = np.where(arr < 128)
    img = im.crop((x.min(), y.min(), x.max() + 1, y.max() + 1))
    img = ImageOps.contain(img, (150, 150), Image.Resampling.LANCZOS)
    data = Image.new("L", (192, 192), 255)
    data.paste(img, ((192 - img.width) // 2, (192 - img.height) // 2))
    return data


def main():
    root = CACHE / "images"
    root.mkdir(parents=True, exist_ok=True)
    manifest = []
    real_cases = list(real())
    random.Random(12604).shuffle(real_cases)
    for cases, prefix in [(real_cases, "R"), (synth(), "S")]:
        for i, (row, img) in enumerate(cases, 1):
            row["id"] = f"{prefix}{i:03}"
            manifest.append(row)
            normalize(img).save(root / (row["id"] + ".png"))
    (CACHE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    from data import ident

    archive = [dict(r) for r in manifest]
    for r in archive:
        if "image_path" in r:
            r["original"] = ident(r.pop("image_path"))
    (ROOT / "visual_manifest.json").write_text(
        json.dumps(archive, ensure_ascii=False) + "\n"
    )
    blind = ROOT / "blind"
    blind.mkdir(exist_ok=True)
    sheet = Image.new("L", (600, 840), 255)
    dr = ImageDraw.Draw(sheet)
    for j in range(11):
        p = f"R{j + 1:03}"
        x = (j % 3) * 200
        y = j // 3 * 210
        sheet.paste(Image.open(root / (p + ".png")), (x, y + 18))
        dr.text((x + 10, y + 5), p, fill=0)
    sheet.save(blind / "sheet.png")
    (blind / "instructions.txt").write_text(
        "Read the eleven Hangul glyphs R001–R011 in sheet.png. For each, decide if its exact strokes make one valid modern Hangul syllable that can be typed. If yes, transcribe that one syllable as you see it. If any component is malformed, there are multiple syllables, or the shape is not a syllable, write X. Best single judgment. Save answers.csv with eleven headerless lines ID,answer. Read no other files or sources.\n"
    )


if __name__ == "__main__":
    main()
