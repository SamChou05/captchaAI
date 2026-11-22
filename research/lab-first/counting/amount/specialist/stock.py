"""Independent stock generation for a blinded validation sample."""

import argparse
import hashlib
import re
from pathlib import Path

import mlx.core as mx

from menus import CAP, MENU_SUFFIX, object_questions
from run import MODEL, SUFFIX, parse, read, save


def reference(args):
    # run.py has resolved the sibling task-1 specialist before this import.
    from reference import Reference

    mx.set_cache_limit(512 * 1024**2)
    mx.set_wired_limit(9 * 1024**3)
    return Reference(args.root, args.checkpoint)


def selected(rows):
    # One independently selected ID per distinct menu.
    key = lambda s: hashlib.sha256(("amount/473/" + s).encode()).hexdigest()
    for arity in (3, 5):
        qs = sorted(
            {r["question"] for r in rows if len(r["choices"]) == arity}, key=key
        )
        for q in qs:
            yield min(
                (r for r in rows if r["question"] == q), key=lambda r: key(r["id"])
            )


def get_points(answer):
    pts = re.findall(r"<POINT_\d+><POINT_\d+><POINT_\d+>", answer)
    if len(pts) >= CAP:
        return CAP
    if pts and ("</point" in answer or "<POINT_392>" in answer):
        return len(pts)
    number = parse(answer)
    if number is not None:
        return min(CAP, number)
    return None


def sample(args, rows):
    model = reference(args)
    results = {v["id"]: v for v in read(args.output)} if args.output.exists() else {}
    for r in selected(rows):
        ident = r["id"]
        if ident in results:
            continue
        raw = []
        for name, q in object_questions(r):
            req = dict(r, question=q)
            pts = model.generate(req, "", 120)
            num = model.generate(req, SUFFIX, 4)
            raw.append(
                {
                    "name": name,
                    "points": pts,
                    "count": get_points(pts),
                    "direct": num,
                    "numeric": parse(num),
                }
            )
        menu = model.generate(r, MENU_SUFFIX, 4)
        results[ident] = {"id": ident, "objects": raw, "menu": menu}
        save(args.output, results.values())
        print(len(results), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("/private/tmp/lab-first/amount"))
    cli.add_argument("--checkpoint", default=MODEL)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    sample(args, read(args.root / "manifest.jsonl"))
