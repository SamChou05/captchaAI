"""Freeze a content-only VideoPhy-2 sample, then join published outcomes."""

import ast
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(os.getenv("VIDEOPHY_CSV", "/private/tmp/lab-first/physics"))
STATUS = {
    "physics_rules_followed": "Y",
    "physics_rules_unfollowed": "N",
    "physics_rules_cannot_be_determined": "?",
}
SAFETY = re.compile(
    r"""\b(?:knif\w*|knives|axe\w*|sword\w*|machete\w*|archer\w*|arrows?|guns?|gunshot\w*|shoot(?:s|ing)?(?!\s+(?:a\s+)?basketball)|bullet\w*|rifle\w*|weapon\w*|explos\w*|explod\w*|bomb\w*|fire(?:arm\w*|work\w*)?|flam\w*|smok\w*|cig\w*|tobacco|beer|wine|vodka|alcohol\w*|whisk[ey]+|nunch\w*|javelin\w*|hammer\w*|sledge\w*|saw\w*|blade\w*|chisel\w*|punch\w*|boxer\w*|boxing|fight\w*|attack\w*|battle\w*|injur\w*|blood\w*|violent\w*|danger\w*|accident\w*|tackl\w*|crash\w*|demoli\w*|smash\w*|shatter\w*|burn\w*|child\w*|bab(?:y|ies)|toddler\w*|kids?|boy\w*|girl\w*|police\w*|military|soldier\w*|detective|cliff\w*|drown\w*|bungee|check(?:s|ed|ing)?\s+(?:another\s+)?player|dart\w*)\b""",
    re.I,
)
ABSTRACT = re.compile(
    r"\b(?:force|forces|energy|friction|momentum|pressure|gravity|mass|temperature|heat|tension|conservation|torque|inertia|density|sound|hear|noise|resistance|caus\w*|should|must|would|its|it)\b",
    re.I,
)


def parse(s):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return []


def digest(*args):
    return hashlib.sha256(("rulepanel-4831:" + "|".join(args)).encode()).hexdigest()


def read(split):
    with (ROOT / (split + ".data")).open() as f:
        return list(csv.DictReader(f))


def generator(r):
    if r.get("model_name"):
        return r["model_name"]
    return {"hunyuan": "hunyuan", "cogvideoX5b": "cogvideo", "cosmos": "cosmos"}[
        urlparse(r["video_url"]).path.split("/")[1].split("_")[0]
    ]


def candidates(split):
    rows = read(split)
    match = defaultdict(list)
    for r in rows:
        cap = r["caption"]
        name = generator(r)
        if (split == "test" and name == "hunyuan") or SAFETY.search(
            cap + " " + r["action"]
        ):
            continue
        # Membership only. Status identities discarded before randomization.
        texts = Counter(t for k in STATUS for t in parse(r[k]))
        metadata = set(parse(r["metadata_rules"]))
        for rule in sorted(metadata & set(texts)):
            if (
                texts[rule] != 1
                or not 3 <= len(rule.split()) <= 10
                or SAFETY.search(rule)
            ):
                continue
            match[cap, rule].append((name, r["video_url"]))
    return {
        k: sorted(vs)
        for k, vs in match.items()
        if split == "train" or len({v[0] for v in vs}) > 1
    }


def shortlist(split, omit=()):
    choices = defaultdict(list)
    for (text, rule), vs in candidates(split).items():
        if rule in omit:
            continue
        choices[text].append((rule, vs))
    return [
        (
            cap,
            *min(
                choices[cap],
                key=lambda v: (len(ABSTRACT.findall(v[0])), digest(cap, v[0])),
            ),
        )
        for cap in sorted(choices, key=lambda i: digest(split, i))
    ]


# Positions in the deterministic, content-only shortlists after a manual
# wording and ordinary-action screen. No annotation values in this view.
# fmt: off
POSITIONS={'train':[1,3,5,6,9,11,12,13,14,15,16,17,18,19,20,22,23,24,25,26,28,29,31,34,36,39,40,43,47,48,51,52,53,54,55,56,57,58,59,61,63,64,66,68,71,72,73,75,79,80,81,84,85,88,89,90,92,95,96,97,98,99,100,101,102,104,106,108,109,110,112,114,115,119,124,125,126,131,132,133,134,136,137,138,139,140,141,143,149,150,152,153,155,158,159,160,161,162,164,166,168,169,171,172,173,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,195,196,197,199],'test':[2,4,5,8,13,16,17,19,20,21,23,24,25,27,29,31,32,34,35,37,38,39,40,42,45,46,47,48,50,51,53,55,58,59,60,61,62,63,64,65,69,70,71,73,75,76,77,79,80,81,82,83,87,90,91,92,97,100,102,104,105,106,107,108,109,112,113,114,115,117,118,119,120,121,122,123,124,126,127,129,130,132,134,135,136,139,140,142,143,144,145,146,148,149,150,151]}

# fmt: on
def freeze():
    test = shortlist("test")
    caps = {r["caption"] for r in read("test")}
    train = [r for r in shortlist("train", {x[1] for x in test}) if r[0] not in caps]
    blind = []
    for split, options in [("train", train), ("test", test)]:
        for j, pos in enumerate(POSITIONS[split], 1):
            caption, rule, videos = options[pos - 1]
            k = 1 if split == "train" else 2
            group = sorted(
                videos, key=lambda x: digest("generator", caption, rule, x[0])
            )[:k]
            assert len(set(v[0] for v in group)) == k
            for name, url in group:
                uid = "P" + digest("id", url)[:9]
                blind.append(
                    dict(
                        id=uid,
                        split=split,
                        pair=(f"Q{j:03}" if k == 2 else None),
                        caption=caption,
                        rule=rule,
                        generator=name,
                        url=url,
                        path="videos/" + uid + ".mp4",
                    )
                )
    assert len(blind) == len({r["id"] for r in blind}) == 320
    return blind


def dump(name, rows):
    content = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in rows)
    p = Path(name + ".jsonl")
    if p.exists():
        assert p.read_text() == content
    else:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(p)


def main():
    blind = freeze()
    dump("blind_manifest", blind)
    label = []
    data = {v["video_url"]: v for split in ["test", "train"] for v in read(split)}
    for key in blind:
        r = data[key["url"]]
        matches = [code for s, code in STATUS.items() if key["rule"] in parse(r[s])]
        assert len(matches) == 1
        label.append(
            dict(**key, rule_label=matches[0], pc=float(r["pc"]), sa=float(r["sa"]))
        )
    dump("manifest", label)


if __name__ == "__main__":
    main()
