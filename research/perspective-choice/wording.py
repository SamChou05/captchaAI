"""Replay wording policies using paired commands issued to each listener."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("trials.csv.gz")


def cases(path, require_prior=True):
    people = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        for r in csv.DictReader(stream):
            if r["arm"] in ("1a", "1b") and r["practice"] == "0":
                r["trial"] = int(r["trial"])
                people[r["arm"], r["file"]].append(r)
    assert len(people) == 188
    for who, rows in people.items():
        rows.sort(key=lambda r: r["trial"])
        first = next(
            r for r in rows if r["conflict"] == "1" and r["cue"] in ("left", "right")
        )
        boards = defaultdict(dict)
        for r in rows:
            boards[r["layout"], r["seat"]].setdefault(r["cue"], r)
        for (layout, seat), board in boards.items():
            if (
                require_prior
                and min(r["trial"] for r in board.values()) <= first["trial"]
            ):
                continue
            if (
                not {"left", "right"} <= board.keys()
                or board["left"]["conflict"] != "1"
            ):
                continue
            scores = []
            first_per_axis = []
            speaker_folders = []
            alternate = "lateral_only"
            for a, b in [("left", "right"), ("front", "back")]:
                if a not in board or b not in board:
                    continue
                assert board[a]["speaker"] != board[b]["speaker"]
                assert board[a]["conflict"] == board[b]["conflict"]
                correct = (
                    sum(board[cue]["choice"] == board[cue]["speaker"] for cue in [a, b])
                    / 2
                )
                scores.extend([correct, 1 - correct])
                initial = min((board[a], board[b]), key=lambda r: r["trial"])
                first_per_axis.append(initial["choice"] == initial["speaker"])
                speaker_folders.extend([board[a]["speaker"], board[b]["speaker"]])
                if a == "front":
                    alternate = (
                        "shared_axis"
                        if board[a]["conflict"] == "0"
                        else "both_conflict"
                    )
            yield {
                "person": who,
                "schedule": first["schedule"],
                "board": (first["arm"], layout, seat, len(scores)),
                "kind": alternate,
                "is_test": layout != first["layout"] and seat != first["seat"],
                "first_prompt": first["trial"] == 2,
                "speaker_frame": first["choice"] == first["speaker"],
                "scores": np.array(scores),
                "first_per_axis": first_per_axis,
                "speaker_folders": speaker_folders,
            }


def expected(y, forecast):
    best = np.isclose(forecast, np.max(forecast), rtol=0, atol=1e-10)
    return y[: len(best)][best].mean()


def decide(rows):
    boards = defaultdict(list)
    same_schedule = defaultdict(dict)
    for r in rows:
        boards[r["board"]].append(r)
        same_schedule[r["schedule"], r["person"][0]][r["person"]] = r["speaker_frame"]
    for r in rows:
        if not r["is_test"]:
            continue
        train = [x for x in boards[r["board"]] if x["schedule"] != r["schedule"]]
        if not train:
            # One table is first seen after calibration on only one schedule.
            # Pool its mirror with the same alignment of the two axes.
            train = [
                x
                for x in rows
                if x["schedule"] != r["schedule"]
                and x["board"][0] == r["board"][0]
                and x["kind"] == r["kind"]
            ]
        assert train and all(x["person"] != r["person"] for x in train)
        population = np.mean([x["scores"] for x in train], axis=0)
        priors = {}
        for frame in (True, False):
            training = [x["scores"] for x in train if x["speaker_frame"] == frame]
            priors[frame] = (5 * population + sum(training)) / (5 + len(training))
        personal = priors[r["speaker_frame"]]
        y = r["scores"]
        peers = same_schedule[r["schedule"], r["person"][0]]
        other_rate = np.mean([v for k, v in peers.items() if k != r["person"]])
        metrics = {
            "always_speaker": y[0],
            "copy_first_frame": y[0 if r["speaker_frame"] else 1],
            "population_lateral": expected(y, population[:2]),
            "personal_lateral": expected(y, personal[:2]),
            "population_either_axis": expected(y, population),
            "personal_either_axis": expected(y, personal),
            "shared_else_population": y[2]
            if r["kind"] == "shared_axis"
            else expected(y, population[:2]),
            "other_person_either_axis": other_rate * expected(y, priors[True])
            + (1 - other_rate) * expected(y, priors[False]),
        }
        for k in ["lateral", "either_axis"]:
            metrics["gain_" + k] = metrics["personal_" + k] - metrics["population_" + k]
        yield r, metrics


def summarize(records):
    people = defaultdict(list)
    for case, score in records:
        people[case["person"]].append(score)
    result = {"people": len(people), "tables": len(records)}
    rng = np.random.default_rng(8173)
    draws = rng.integers(len(people), size=(5000, len(people)))
    counts = np.array([len(scores) for scores in people.values()])
    for metric in records[0][1]:
        totals = np.array(
            [sum(r[metric] for r in scores) for scores in people.values()]
        )
        result[metric] = totals.sum() / counts.sum()
        if metric.startswith("gain_"):
            boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            result[metric + "_95pct"] = np.quantile(boot, [0.025, 0.975]).tolist()
    return result


def evaluate(path):
    records = list(decide(list(cases(path))))
    assert len(records) == 418
    groups = defaultdict(list)
    for row, score in records:
        names = ["all", row["kind"]]
        if row["first_prompt"]:
            names.append("calibration_at_first_postpractice_trial")
        if row["kind"] != "shared_axis":
            names.append("no_shared_axis")
        for name in names:
            groups[name].append((row, score))
    return {name: summarize(values) for name, values in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SOURCE)
    print(json.dumps(evaluate(parser.parse_args().data), indent=2, allow_nan=False))
