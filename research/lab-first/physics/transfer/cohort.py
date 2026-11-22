"""Label-blind matched-prompt selection in the released VideoFeedback2 files."""

import hashlib, json, re
from collections import defaultdict
from pathlib import Path


def key(name):
    return hashlib.sha256(("physics-transfer-20261121-" + name).encode()).hexdigest()


TIER = {
    s: i + 1
    for i, syms in enumerate(["rstywAg", "vqchfu", "ezxbnpam", "dijk"])
    for s in syms
}
# Restrict to ordinary benign scenes and broadly distributable questions.
avoid = re.compile(
    r"\b(?:weapon\w*|gun\w*|shoot\w*|rifle\w*|pistol\w*|sword\w*|blade\w*|knife\w*|knives|war\w*|battle\w*|fight\w*|soldier\w*|military|blood\w*|dead\w*|death|died|victim\w*|attack\w*|hunt\w*|kill\w*|hurt\w*|wound\w*|injur\w*|corpse\w*|scream\w*|horror|sinister|nightmare\w*|explos\w*|explod\w*|bomb\w*|crash\w*|accident\w*|fire\w*|police\w*|erotic\w*|sexy|bikini\w*|nude\w*|naked\w*|lingerie|seduc\w*|breast\w*|sex\w*|boy\w*|girl\w*|kids?|child\w*|teen\w*|minor\w*|toddler\w*|bab(?:y|ies)|school\w*|pregnan\w*|surge\w*|hospital\w*|illness\w*|sick\w*|disease\w*|religio\w*|politic\w*)\b",
    re.I,
)
test = json.load(open("test.json"))
train = json.load(open("train.json"))
generator = {v["video_name"][7:]: v["video_url"].split("/")[-2] for v in test}
by_num = defaultdict(dict)
for a in train:
    name = a["problem_id"]
    if name[7:] == "y":
        continue
    by_num[name[:6]][name] = a
rows = []
seen = set()
for a in sorted(test, key=lambda r: key(r["video_name"])):
    name = a["video_name"]
    if a["prompt"] in seen or avoid.search(a["prompt"]):
        continue
    candidates = sorted(by_num[name[:6]], key=key)
    same = len(seen) % 2 == 0
    if same:
        candidates = [b for b in candidates if TIER[b[7:]] == TIER[name[7:]]]
    if not candidates:
        continue
    bname = candidates[0]
    b = by_num[name[:6]][bname]
    assert a["prompt"].strip()[:80] in b["problem"]
    seen.add(a["prompt"])
    scores = [int(s) for s in re.findall(r": ([1-5])", b["solution"])]
    assert len(scores) == 3
    burl = "/".join(
        a["video_url"].split("/")[:-2] + [generator[bname[7:]], bname + ".mp4"]
    )
    for uid, source, url, values in [
        (
            name,
            "test",
            a["video_url"],
            [a[f"{x}_score"] for x in ["visual", "t2v", "phy"]],
        ),
        (bname, "train", burl, scores),
    ]:
        opaque = "F" + key(uid)[:10]
        rows.append(
            dict(
                id=opaque,
                name=uid,
                source=source,
                pair=name[:6],
                prompt=a["prompt"],
                generator=url.split("/")[-2],
                tier=TIER[uid[7:]],
                match="same" if same else "random",
                url=url,
                path="videos/" + opaque + ".mp4",
                vq=values[0],
                ta=values[1],
                pc=values[2],
            )
        )
    if len(seen) == 128:
        break
assert len(rows) == 256 and len({r["id"] for r in rows}) == 256
rows.sort(key=lambda r: (r["source"] != "test", key("blind" + r["id"])))
Path("data").mkdir(exist_ok=True)
with (
    open("data/manifest.jsonl", "w") as f,
    open("data/blind_manifest.jsonl", "w") as dst,
):
    for v in rows:
        print(json.dumps(v), file=f)
        print(
            json.dumps({k: v[k] for k in ["id", "url", "path"]} | {"rule": ""}),
            file=dst,
        )
