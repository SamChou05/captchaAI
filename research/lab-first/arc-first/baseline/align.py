"""Compare exact 64×64 numeric boards for public demo prefixes, exporting aggregates."""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from download import timelines
from extract import PREFIX, parse_action, records

ACTION_FILE = Path("../numeric")


def board_original(board):
    assert len(board) == 64 and all(len(row) == 64 for row in board)
    return b"".join(bytes(line) for line in board)


def source_events():
    decoder = json.JSONDecoder()
    for record in records():
        index = 1
        trajectory = record["trajectory"]
        start = None
        actions = []
        results = []
        while len(actions) < PREFIX:
            pos = trajectory.find("{", index)
            if pos < 0:
                break
            entry, index = decoder.raw_decode(trajectory, pos)
            entry = entry["data"]
            result = board_original(entry["frame"][-1])
            action = tuple(parse_action(entry))
            if start is None and not actions and action == (0,):
                start = result
                continue
            actions.append(action)
            results.append(result)
        cohort = "original" if start is not None else "legacy"
        yield (record["env"], cohort, start, actions, results)


def board_new(frame):
    assert frame["w"] == frame["h"] == 64
    data = b"".join(bytes([int(v) & 15]) * (int(v) >> 4) for v in frame["runs"])
    assert len(data) == 4096
    return data


def action_new(move):
    code = int(move["action_id"])
    return (code, move["x"], move["y"]) if code == 6 else (code,)


def comparison_events(stats):
    for rec in timelines():
        source = Path(rec["path"])
        game = source.parts[1]
        cache = Path("cache") / rec["sha256"]
        assert hashlib.sha256(cache.read_bytes()).hexdigest() == rec["sha256"]
        timeline = json.load(gzip.open(cache))
        meta = json.loads((ACTION_FILE / source.with_name("actions.json")).read_text())
        assert meta["human"] == (source.parts[2] != "llm")
        if meta["human"]:
            points = timeline["points"]
            assert points[0]["kind"] == "start"
            start = board_new(timeline["frames"][points[0]["frame_index"]])
            actual = list(
                islice((p for p in points if p["kind"] in ("action", "undo")), PREFIX)
            )
            actions = [
                (-1,) if p["kind"] == "undo" else action_new(p["action"])
                for p in actual
            ]
            frames = [p["frame_index"] for p in actual]
            observed = json.loads(
                (ACTION_FILE / source.with_name("observed_actions.json")).read_text()
            )["observed"]
            all_actions = [
                (-1,) if p["kind"] == "live_action_undone" else action_new(p["action"])
                for p in observed
            ]
            if actions != all_actions[: len(actions)]:
                stats[game]["observed_order_diff"] += 1
                ordered = sorted(observed, key=lambda p: p["turn"])
                assert all(p["kind"] == "live_action_executed" for p in ordered)
                assert [action_new(p["action"]) for p in ordered] == actions
            canonical = [tuple(v) for v in meta["actions"]]
            stats[game]["canonical_vs_timeline_diff"] += int(actions != canonical)
            stats[game]["undo_events"] += actions.count((-1,))
            assert len(actions) == 16
            kind = "think"
        else:
            assert timeline["alignment"] == "after_action"
            start = None
            actions = [tuple(a) for a in meta["actions"]]
            frames = timeline["action_frames"][:PREFIX]
            kind = "model"
        stats[game][kind + "_runs"] += 1
        stats[game][kind + "_level1"] += int(
            meta["level1"] is not None and meta["level1"]["completed"]
        )
        assert len(frames) == len(actions)
        results = [board_new(timeline["frames"][idx]) for idx in frames]
        yield (game, kind, start, actions, results)


def compare(source, target):
    starts = {s for s, _, _ in source if s is not None}
    target_starts = {s for s, _, _ in target if s is not None}
    by_prefix = defaultdict(set)
    for _, actions, boards in source:
        for i, b in enumerate(boards):
            by_prefix[tuple(actions[: i + 1])].add(b)
    c = Counter(
        start_matched=0,
        first_shared=0,
        first_equal=0,
        prefix_shared=0,
        prefix_equal=0,
        runs_prefix_match=0,
        runs_prefix_differ=0,
        runs_shared_board=0,
        max_matching_depth=0,
        max_pixel_diff=0,
    )
    all_boards = {b for _, __, seq in source for b in seq} | starts
    for initial, actions, boards in target:
        c["start_matched"] += int(initial in starts)
        matched = False
        differ = False
        for i, b in enumerate(boards):
            candidate = by_prefix.get(tuple(actions[: i + 1]))
            if candidate:
                c["prefix_shared"] += 1
                c["prefix_equal"] += int(b in candidate)
                if i == 0:
                    c["first_shared"] += 1
                    c["first_equal"] += int(b in candidate)
                if b in candidate:
                    matched = True
                    c["max_matching_depth"] = max(c["max_matching_depth"], i + 1)
                else:
                    differ = True
                    distance = min(sum(v != u for v, u in zip(b, z)) for z in candidate)
                    c["max_pixel_diff"] = max(c["max_pixel_diff"], distance)
        c["runs_prefix_match"] += int(matched)
        c["runs_prefix_differ"] += int(differ)
        c["runs_shared_board"] += int(any(x in all_boards for x in boards))
    delta = [sum(x != y for x, y in zip(a, b)) for a in starts for b in target_starts]
    return dict(
        source_n=len(source),
        target_n=len(target),
        source_start_types=len(starts),
        target_start_types=len(target_starts),
        min_start_pixel_diff=min(delta) if delta else None,
        source_prefix_ambiguous=sum(len(v) > 1 for v in by_prefix.values()),
        **c,
    )


def main():
    games = defaultdict(lambda: defaultdict(list))
    stats = defaultdict(Counter)
    for source in (source_events(), comparison_events(stats)):
        for game, cohort, start, actions, boards in source:
            games[game][cohort].append((start, actions, boards))
    Path("source_audit.json").write_text(
        json.dumps(stats, sort_keys=True, indent=2) + "\n"
    )
    table = []
    for game, sets in sorted(games.items()):
        sets["all_original"] = sets["original"] + sets["legacy"]
        for source, target in [
            ("all_original", "think"),
            ("all_original", "model"),
            ("original", "think"),
            ("original", "model"),
            ("think", "model"),
            ("think", "legacy"),
            ("original", "legacy"),
        ]:
            if sets[source] and sets[target]:
                table.append(
                    dict(
                        game=game,
                        source=source,
                        target=target,
                        **compare(sets[source], sets[target]),
                    )
                )
    with open("alignment.csv", "w") as out:
        writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
