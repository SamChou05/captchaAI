"""Collect or replay three-decision visual control in the motion lab."""

import argparse
import base64
import gzip
import hashlib
import http.client
import itertools
import json
import random
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAMES = ("handoff", "ferry", "signal")
PROFILES = {"qwen": 12, "gemma": 12, "qwen1024": 3}
TICKS = (0, 24, 48)
END = 72
FPS = 30
PROMPT = (
    "{instruction} The frames are in time order, latest at tick {tick}/72. "
    "Point to the {target} in the last frame. "
    "Give its coordinates as [x,y] normalized 0–1000."
)
TARGETS = {
    "Catch the Handoff": "landing spot of the orange parcel",
    "Steady the Ferry": "position opposite the crates where the gold weight should go to balance the boat",
    "Send a Signal": "goal position for the parcel (guide toward the star during SIGNAL, aim for the basket during LAND)",
}
OPTS = {
    "max_tokens": 16,
    "temperature": 0,
    "seed": 42,
    "cache_prompt": False,
    "grammar": 'root ::= "[" x ", " x "]"\nx ::= "1000" | [1-9] [0-9]? [0-9]? | "0"',
}


def render(bridge, case, actions, frames):
    req = {**case, "actions": actions, "frames": frames}
    bridge.stdin.write(json.dumps(req) + "\n")
    bridge.stdin.flush()
    view = json.loads(bridge.stdout.readline())
    if "error" in view:
        raise RuntimeError(view["error"])
    assert len(view["images"]) == len(frames)
    assert (len(actions) == END) == (view["result"] is not None)
    return view


def predict(port, tick, view):
    start = time.perf_counter_ns()
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + s}}
        for s in view["images"]
    ]
    text = PROMPT.format(
        instruction=view["instruction"], target=TARGETS[view["title"]], tick=tick
    )
    content.append({"type": "text", "text": text})
    req = {**OPTS, "messages": [{"role": "user", "content": content}]}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(req),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise ValueError(result)
        xy = json.loads(result["choices"][0]["message"]["content"])
        assert 0 <= xy[0] <= 1000
        elapsed = time.perf_counter_ns() - start
    finally:
        conn.close()
    assert result["timings"]["cache_n"] == 0
    return xy, elapsed


def tick_delay(ns):
    return (ns * FPS + 999_999_999) // 1_000_000_000


def frames_at(tick):
    return [max(0, tick + dt) for dt in (-8, -4, 0)]


def episode(bridge, case, arm, reader):
    """Use one serial call at a time. A reply just on a boundary is available."""
    actions = [0.5] * END
    calls = []
    due = 0
    digest = hashlib.sha256()
    for tick in TICKS:
        if due > tick:
            continue
        view = render(bridge, case, actions[:tick], frames_at(tick))
        for im in view["images"]:
            digest.update(hashlib.sha256(base64.b64decode(im)).digest())
        xy, ns = reader(tick, view)
        assert len(xy) == 2 and all(type(x) is int and 0 <= x <= 1000 for x in xy)
        assert (ns is None and arm == "paused") or (type(ns) is int and ns >= 0)
        calls.append({"tick": tick, "xy": xy, "elapsed_ns": ns})
        due = tick + (tick_delay(ns) if arm == "latency" else 0)
        if due < END:
            actions[due:] = [xy[0] / 1000] * (END - due)
    success = render(bridge, case, actions, [])["result"]["success"]
    return {
        "case": case,
        "arm": arm,
        "calls": calls,
        "success": success,
        "frames_sha256": digest.hexdigest(),
    }, actions


def scenes(profile):
    rng = random.Random(7109)
    for seed in range(910001, 910001 + PROFILES[profile]):
        batch = [
            {"game": g, "seed": seed, "level": level, "variant": v}
            for g, level, v in itertools.product(GAMES, range(2), range(2))
        ]
        rng.shuffle(batch)
        for case in batch:
            arms = ["paused", "latency"]
            rng.shuffle(arms)
            if profile == "qwen1024":
                arms = ["latency", "paused"]
            yield case, arms


def collect(bridge, profile, port):
    high = profile == "qwen1024"
    warm = (
        [("handoff", 1004, t) for t in TICKS] if high else [(g, 1002, 0) for g in GAMES]
    )
    for game, seed, tick in warm:
        view = render(
            bridge,
            {"game": game, "seed": seed, "level": 0, "variant": 0},
            [0.5] * tick,
            frames_at(tick),
        )
        predict(port, tick, view)
    cache = {}
    for case, arms in scenes(profile):
        for arm in arms:

            def reader(tick, view, arm=arm):
                if not high:
                    return predict(port, tick, view)
                key = (tick, view["title"], view["instruction"], *view["images"])
                if arm == "paused" and key in cache:
                    return cache[key], None
                xy, ns = predict(port, tick, view)
                cache[key] = xy
                return xy, ns

            row, _ = episode(bridge, case, arm, reader)
            print(json.dumps({"profile": profile, **row}), flush=True)


def replay(bridge, path, check_frames):
    with gzip.open(path, "rt") as f:
        records = [json.loads(line) for line in f]
    expected = [
        (p, case, arm)
        for p in dict.fromkeys(r["profile"] for r in records)
        for case, arms in scenes(p)
        for arm in arms
    ]
    assert (
        records and [(r["profile"], r["case"], r["arm"]) for r in records] == expected
    )
    groups = defaultdict(dict)
    for r in records:
        calls = iter(r["calls"])

        def reader(tick, view, calls=calls):
            call = next(calls)
            assert call["tick"] == tick
            return call["xy"], call["elapsed_ns"]

        c = r["case"]
        out, actions = episode(bridge, c, r["arm"], reader)
        assert out["calls"] == r["calls"] and out["success"] == r["success"], c
        if check_frames:
            assert out["frames_sha256"] == r["frames_sha256"], c
        group = groups[r["profile"], c["game"]]
        key = (c["seed"], c["level"], c["variant"])
        if key not in group:
            center = render(bridge, c, [0.5] * END, [])["result"]["success"]
            group[key] = {"center": {"success": center}}
        group[key][r["arm"]] = {**out, "actions": actions}
    return groups


def score(rows):
    calls = [call for r in rows for call in r["latency"]["calls"]]
    ms = [c["elapsed_ns"] / 1e6 for c in calls]
    success = {
        arm: sum(r[arm]["success"] for r in rows)
        for arm in ("center", "paused", "latency")
    }
    return {
        "scenes": len(rows),
        "success": success,
        "latency_only": sum(
            r["latency"]["success"] and not r["paused"]["success"] for r in rows
        ),
        "paused_only": sum(
            r["paused"]["success"] and not r["latency"]["success"] for r in rows
        ),
        "live_calls": len(calls),
        "skipped": 3 * len(rows) - len(calls),
        "arrived_after_play": sum(
            c["tick"] + tick_delay(c["elapsed_ns"]) >= END for c in calls
        ),
        "median_ms": statistics.median(ms),
        "p95_ms": statistics.quantiles(ms, n=100, method="inclusive")[94],
    }


def switched(bridge, group):
    successes = []
    for (seed, level, v), scene in group.items():
        for (other, l2, v2), donor in group.items():
            if seed != other and (level, v) == (l2, v2):
                case = scene["latency"]["case"]
                result = render(bridge, case, donor["latency"]["actions"], [])["result"]
                successes.append(result["success"])
    return statistics.mean(successes)


def report(bridge, groups):
    all_rows = defaultdict(list)
    summary = defaultdict(dict)
    for (name, game), group in groups.items():
        rows = list(group.values())
        stats = score(rows)
        stats["live_success_by_level_variant"] = [
            [
                sum(
                    v["latency"]["success"]
                    for (_, l, b), v in group.items()
                    if l == level and b == variant
                )
                for variant in (0, 1)
            ]
            for level in (0, 1)
        ]
        stats["other_seed_live_success_rate"] = switched(bridge, group)
        stats["first_three"] = score(
            [v for (s, _, _), v in group.items() if s <= 910003]
        )
        summary[name][game] = stats
        all_rows[name].extend(rows)
    for name, rows in all_rows.items():
        summary[name]["all"] = score(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    new = sub.add_parser("collect")
    new.add_argument("profile", choices=list(PROFILES))
    new.add_argument("--port", default=49177, type=int)
    old = sub.add_parser("replay")
    old.add_argument(
        "path", type=Path, nargs="?", default=HERE / "observations.jsonl.gz"
    )
    old.add_argument("--check-frames", action="store_true")
    args = parser.parse_args()
    with subprocess.Popen(
        ["node", str(HERE.parent / "bridge.cjs")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as bridge:
        if args.cmd == "collect":
            collect(bridge, args.profile, args.port)
        else:
            print(
                json.dumps(
                    report(bridge, replay(bridge, args.path, args.check_frames)),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
