"""Create and advance anonymized motion-game observation sheets."""

import base64
import csv
import hashlib
import io
import itertools
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

root = Path(os.environ.get("MOTION_READERS", "/private/tmp/motion-readers"))
GAMES = ("handoff", "ferry", "signal")
TICKS = (0, 24, 48)


def records(game, tick):
    items = list(itertools.product(range(910001, 910013), (0, 1), (0, 1)))
    random.Random(f"motion-readers-117-{game}-{tick}").shuffle(items)
    return items


def code(game, episode):
    return hashlib.sha256(f"roundtrip-{game}-{episode}".encode()).hexdigest()[:4]


def bridge(commands):
    path = Path(__file__).resolve().parents[1] / "bridge.cjs"
    env = os.environ.copy()
    env.setdefault("NODE_PATH", "/private/tmp/motion-deps/node_modules")
    proc = subprocess.run(
        ["node", str(path)],
        env=env,
        input="".join(json.dumps(x) + "\n" for x in commands),
        capture_output=True,
        text=True,
        check=True,
    )
    out = [json.loads(x) for x in proc.stdout.splitlines()]
    if len(out) != len(commands):
        raise ValueError("Missing simulation response")
    for item in out:
        if "error" in item:
            raise ValueError(item["error"])
    return out


def request(game, ep, actions, ticks):
    return {
        "game": game,
        "seed": ep[0],
        "level": ep[1],
        "variant": ep[2],
        "actions": actions,
        "frames": ticks,
    }


def prefix(game, tick):
    saved = {ep: [] for ep in records(game, 0)}
    for t in TICKS:
        if t >= tick:
            break
        with (root / "private" / f"{game}-{t}.csv").open() as f:
            rs = list(csv.DictReader(f))
        for ep, r in zip(records(game, t), rs, strict=True):
            assert r["id"] == code(game, ep)
            saved[ep].extend([float(r["action"])] * 24)
    return saved


def generate(game, tick):
    items = records(game, tick)
    assert len({code(game, e) for e in items}) == 48
    actions = prefix(game, tick)
    frames = [0] if tick == 0 else [tick - 8, tick - 4, tick]
    data = bridge([request(game, e, actions[e], frames) for e in items])
    folder = root / "blind" / game / str(tick)
    work = folder.with_name(f"{tick}-building")
    work.mkdir(parents=True, exist_ok=True)
    n = 12 if tick == 0 else 6
    for i in range(0, 48, n):
        sheet = Image.new("RGB", (1086, 4 * 260 if tick == 0 else 6 * 260), "white")
        draw = ImageDraw.Draw(sheet)
        for j, r in enumerate(data[i : i + n]):
            assert r["result"] is None
            x, y = ((j % 3) * 362, (j // 3) * 260) if not tick else (0, j * 260)
            draw.text(
                (x + 6, y + 1),
                f"{i + j + 1:02}   #{code(game, items[i + j])}",
                fill="black",
                font_size=15,
            )
            for k, raw in enumerate(r["images"]):
                img = Image.open(io.BytesIO(base64.b64decode(raw)))
                assert img.size == (360, 240)
                sheet.paste(img, (x + 362 * k, y + 19))
        sheet.save(work / f"{1 + i // n:02d}.png", compress_level=2)
    (work / "instruction.txt").write_text(data[0]["instruction"] + "\n")
    work.rename(folder)


def submit(game, tick):
    assert tick in TICKS and (root / "blind" / game / str(tick)).is_dir()
    values = [float(x) for x in re.split(r"[,\s]+", sys.stdin.read().strip())]
    if len(values) != 48 or any(not 0 <= v <= 1 for v in values):
        raise ValueError("Supply 48 numbers from 0 to 1.")
    out = root / "private" / f"{game}-{tick}.csv"
    payload = "id,action\n" + "".join(
        f"{code(game, e)},{v}\n" for e, v in zip(records(game, tick), values)
    )
    if out.exists():
        if out.read_text() != payload:
            raise ValueError("Stage is locked.")
    else:
        out.write_text(payload)
    if tick < 48 and not (root / "blind" / game / str(tick + 24)).is_dir():
        generate(game, tick + 24)
    print(
        "Saved 48 actions. "
        + ("Next sheets ready." if tick < 48 else "Observer complete.")
    )


schedules = ("closed", "hold_first", "hold_second", "other_variant", "center")


def simulate(game, choices):
    jobs = []
    eps = sorted(choices)
    for ep in eps:
        seed, level, v = ep
        a, b, c = choices[ep]
        variants = [
            (a, b, c),
            (a, a, a),
            (a, b, b),
            choices[(seed, level, 1 - v)],
            (0.5, 0.5, 0.5),
        ]
        for steps in variants:
            jobs.append(request(game, ep, [x for x in steps for _ in range(24)], []))
    results = iter(bridge(jobs))
    controls = []
    for ep in eps:
        for donor in eps:
            if ep != donor and ep[1:] == donor[1:]:
                steps = (choices[ep][0], *choices[donor][1:])
                controls.append(
                    request(game, ep, [x for x in steps for _ in range(24)], [])
                )
    alternatives = iter(bridge(controls))
    rows = []
    details = []
    for ep in eps:
        a, b, c = choices[ep]
        seed, level, variant = ep
        row = {
            "game": game,
            "seed": seed,
            "level": level,
            "variant": variant,
            "code": code(game, ep),
            "x0": a,
            "x24": b,
            "x48": c,
        }
        detail = {**row}
        for arm in schedules:
            r = next(results)["result"]
            row[arm] = int(r["success"])
            detail[arm] = r
        row["other_seed_wins_of_11"] = sum(
            next(alternatives)["result"]["success"] for _ in range(11)
        )
        rows.append(row)
        details.append(detail)
    return rows, details


def save(rows, path):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    print("game level variant n", *schedules)
    for game in GAMES:
        block = [r for r in rows if r["game"] == game]
        for level, variant in [("*", "*"), *itertools.product((0, 1), (0, 1))]:
            pick = [
                r
                for r in block
                if (level == "*" or r["level"] == level)
                and (variant == "*" or r["variant"] == variant)
            ]
            print(
                game,
                level,
                variant,
                len(pick),
                *(sum(r[k] for r in pick) for k in schedules),
            )
        print(
            "  other-seed continuation",
            sum(r["other_seed_wins_of_11"] for r in block),
            "of",
            11 * len(block),
        )
        for level in (0, 1):
            scores = [(r["seed"], r["closed"]) for r in block if r["level"] == level]
            counts = [
                sum(x for s, x in scores if s == seed)
                for seed in sorted({s for s, x in scores})
            ]
            print(
                "  pairs",
                level,
                "both/one/neither",
                *(counts.count(i) for i in (2, 1, 0)),
            )


def verify_frames(game, choices, digest):
    """Update a fingerprint of the 336 unannotated RGB observations for this game."""
    jobs = [
        request(
            game,
            ep,
            [x for x in choices[ep] for _ in range(24)],
            [0, 16, 20, 24, 40, 44, 48],
        )
        for ep in sorted(choices)
    ]
    for result in bridge(jobs):
        for image in result["images"]:
            rgb = Image.open(io.BytesIO(base64.b64decode(image))).convert("RGB")
            digest.update(hashlib.sha256(rgb.tobytes()).hexdigest().encode())


def score(assemble, pixels):
    path = (
        root / "responses.csv"
        if assemble
        else Path(__file__).with_name("responses.csv")
    )
    if not assemble:
        with path.open() as f:
            expected = list(csv.DictReader(f))
    collected = []
    extra = []
    digest = hashlib.sha256()
    for game in GAMES:
        if assemble:
            decisions = {
                ep: tuple(xs[t] for t in TICKS) for ep, xs in prefix(game, 72).items()
            }
        else:
            decisions = {}
            for r in expected:
                if r["game"] == game:
                    episode = int(r["seed"]), int(r["level"]), int(r["variant"])
                    decisions[episode] = tuple(float(r[f"x{t}"]) for t in TICKS)
        assert set(decisions) == set(records(game, 0))
        rs, details = simulate(game, decisions)
        collected.extend(rs)
        extra.extend(details)
        if pixels:
            verify_frames(game, decisions, digest)
    if assemble:
        save(collected, path)
        (root / "results.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in extra)
        )
    else:
        actual = [{k: str(v) for k, v in r.items()} for r in collected]
        if actual != expected:
            raise ValueError("Simulation differs from saved scores")
    summarize(collected)
    if pixels:
        print("Pixel fingerprint", digest.hexdigest())
        if (
            digest.hexdigest()
            != "4e62db3fb14378c711ff7e56acd31919f79a1efbe2c799f92abf7124ba8afa88"
        ):
            raise ValueError("Rendered pixels differ from recorded sheets")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else "check"
    if command in ("check", "assemble"):
        score(command == "assemble", "--pixels" in sys.argv[2:])
        return
    game = sys.argv[2]
    if game not in GAMES:
        raise ValueError("Unknown game")
    if command == "init":
        (root / "private").mkdir(exist_ok=True, parents=True)
        generate(game, 0)
    elif command == "submit":
        submit(game, int(sys.argv[3]))
    else:
        raise ValueError(command)


if __name__ == "__main__":
    main()
