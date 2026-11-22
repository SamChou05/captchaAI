"""Cross-check the converted outputs against the raw public JSONL archive and official table."""

import json
import re
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from extract import official


def linked():
    html = Path("official.html").read_text()
    out = {}
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, re.S):
        hits = re.findall(
            r'href="https://arcprize.org/replay/([^"]+)"[^>]*>(.*?)</a>', tr, re.S
        )
        if not hits:
            continue
        fields = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)[:3]
        game, n, wins = [re.sub("<[^>]+>", "", s).strip() for s in fields]
        assert (int(n), int(wins)) == official()[game]
        for record, level in hits:
            out[game, record] = int(re.sub("<[^>]+>", "", level))
    assert len(out) == 250
    return out


def decode(file, game):
    actions = []
    times = []
    t0 = None
    anchored = False
    index = 0
    first = None
    won = False
    maximum = 0
    for line in file:
        if b'"action_input"' not in line:
            continue
        data = re.sub(rb'"frame":\s*\[[^"]*\](?=\s*,)', b'"frame":null', line)
        evt = json.loads(data)
        obj = evt["data"]
        value = str(obj["action_input"]["id"])
        code = 0 if value == "RESET" else int(value.replace("ACTION", ""))
        at = datetime.fromisoformat(evt["timestamp"])
        if t0 is None:
            t0 = at
            if code == 0:
                anchored = True
                continue
        index += 1
        if index <= 16:
            payload = obj["action_input"]["data"]
            actions.append([6, payload["x"], payload["y"]] if code == 6 else [code])
            times.append((at - t0).total_seconds() if anchored else None)
        maximum = max(maximum, obj["levels_completed"])
        if maximum and first is None:
            first = index
        won |= obj["state"] == "WIN"
    return (
        anchored,
        dict(
            game=game,
            actions=actions,
            times_s=times,
            level1=dict(actions=first, completed=first is not None),
            won=won,
        ),
        maximum,
    )


def main():
    ids = linked()
    observed = set()
    counts = Counter()
    level_diff = []
    rows = {True: Counter(), False: Counter()}
    games = official()
    with zipfile.ZipFile("raw.zip") as archive:
        for name in archive.namelist():
            path = Path(name)
            game = path.parts[-2]
            assert game in games and name.endswith(".recording.jsonl")
            with archive.open(name) as f:
                anchor, r, maximum = decode(f, game)
            rows[anchor][json.dumps(r, sort_keys=True)] += 1
            key = (game, path.name.partition(".")[0])
            if key in ids:
                observed.add(key)
                counts["anchored" if anchor else "legacy"] += 1
                if maximum != ids[key]:
                    level_diff.append(
                        dict(game=game, official_level=ids[key], raw_max=maximum)
                    )
    for a, filename in [(True, "original.jsonl"), (False, "legacy.jsonl")]:
        expected = Counter(
            json.dumps(json.loads(x), sort_keys=True) for x in open(filename)
        )
        assert expected == rows[a], (filename, sum((rows[a] - expected).values()))
    missing = sorted(
        [
            dict(game=k[0], official_level=v)
            for k, v in ids.items()
            if k not in observed
        ],
        key=lambda r: (r["game"], r["official_level"]),
    )
    summary = dict(
        raw_matches=sum(x.total() for x in rows.values()),
        official_links=len(ids),
        matched=len(observed),
        matched_by_type=dict(counts),
        missing=missing,
        level_diff=level_diff,
    )
    Path("provenance.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
