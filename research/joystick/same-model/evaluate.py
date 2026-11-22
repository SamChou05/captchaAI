"""Compare independent short blind and full informed readings with pixel-motion baselines."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# Camera movements induce image motion in the opposite direction.
DIRECTIONS = "LRUD"


def movement(panel, arm):
    """Compute four signed direction scores for each candidate from the reader's JPEG."""
    image = cv2.imread(str(panel), cv2.IMREAD_GRAYSCALE)
    rows = 2 if arm == "informed" else 1
    offset = 29 if arm == "informed" else 0
    assert image.shape == (offset + rows * 2 * 149, 6 * 208)
    result = []
    for _ in range(2):
        frames = []
        for _ in range(rows):
            frames.extend(np.hsplit(image[offset + 29 : offset + 149], 6))
            offset += 149
        shift = np.zeros(2)
        for a, b in itertools.pairwise(frames):
            flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            shift += np.median(flow, axis=(0, 1))
        dx, dy = shift
        result.append([dx, -dx, dy, -dy])
    return np.array(result)


def flows(key, folder):
    cv2.setNumThreads(1)
    result = {}
    for pair, by_arm in key.items():
        scores = {}
        for arm, view in by_arm.items():
            panel = folder / arm / f"pair_{view['pos']:02}.jpg"
            motion = movement(panel, arm)
            if view["first"] == "B":
                motion = motion[::-1]
            scores[arm] = motion.tolist()
        result[pair] = scores
    return result


def read_answers(arm, folder):
    result = {}
    for line in (folder / arm / "answers.txt").read_text().splitlines():
        pos, pick, *direction, size = line.split()
        pos = int(pos)
        assert pos not in result
        assert pick in (
            ("A", "B", "?") if arm == "blind" else ("A", "B", "E", "N", "?")
        )
        assert size in (("1", "2") if pick in ("A", "B") else ("0",))
        answer = {"choice": pick, "margin": int(size)}
        if arm == "blind":
            assert len(direction) == 1 and direction[0] in tuple(DIRECTIONS + "?")
            assert (pick == "?") == (direction[0] == "?")
            answer["direction"] = direction[0]
        else:
            assert not direction
        result[pos] = answer
    assert set(result) == set(range(1, 65))
    return result


def decode(view, answers):
    row = answers[view["pos"]].copy()
    if view["first"] == "B" and row["choice"] in ("A", "B"):
        row["choice"] = "B" if row["choice"] == "A" else "A"
    return row


def pick(scores):
    if scores[0] == scores[1]:
        return "?"
    return "A" if scores[0] > scores[1] else "B"


def collect(pairs, key, signals, folder):
    answers = {arm: read_answers(arm, folder) for arm in ("blind", "informed")}
    rows = []
    for pair in pairs:
        pid = pair["pair_id"]
        cmd = pair["command"]
        row = {"pair_id": pid, "command": cmd}
        for arm, ratings in answers.items():
            row[arm] = decode(key[pid][arm], ratings)
        short = np.asarray(signals[pid]["blind"])
        ordered = np.sort(short, axis=1)
        margin = ordered[:, -1] - ordered[:, -2]
        choice = pick(margin)
        selected = short[0 if choice == "A" else 1]
        row["flow_blind"] = {
            "choice": choice,
            "direction": DIRECTIONS[np.argmax(selected)] if choice != "?" else "?",
        }
        row["flow_each"] = [DIRECTIONS[np.argmax(v)] for v in short]
        for arm in answers:
            strength = np.asarray(signals[pid][arm])[:, DIRECTIONS.index(cmd)]
            row["command_flow_" + arm] = pick(strength)
        rows.append(row)
    return rows


def boot(values):
    if not values:
        return None
    values = np.asarray(values, dtype=float)
    draw = np.random.default_rng(7731).integers(len(values), size=(10000, len(values)))
    pct = np.percentile(values[draw].mean(axis=1), [2.5, 97.5])
    return [round(100 * x, 2) for x in (values.mean(), *pct)]


def credit(choice, winner):
    return 0.5 if choice == "?" else float(choice == winner)


def summarize(rows):
    def recovered(r, observer):
        return r[observer]["direction"] == r["command"]

    def scores(rows):
        comparisons = []
        for r in rows:
            win = r["informed"]["choice"]
            if win not in ("A", "B"):
                continue
            vision = credit(r["blind"]["choice"], win)
            latent = credit(r["flow_blind"]["choice"], win)
            aware = credit(r["command_flow_blind"], win)
            full = credit(r["command_flow_informed"], win)
            hybrid = vision if recovered(r, "blind") else aware
            comparisons.append(
                {
                    "vision": vision,
                    "flow_blind": latent,
                    "flow_command": aware,
                    "flow_full": full,
                    "hybrid": hybrid,
                    "vision_minus_blind_flow": vision - latent,
                    "hybrid_minus_command_flow": hybrid - aware,
                }
            )
        report = {
            "n": len(rows),
            "decisive": len(comparisons),
            "vision_direction": sum(recovered(r, "blind") for r in rows),
            "flow_direction": sum(recovered(r, "flow_blind") for r in rows),
        }
        if comparisons:
            report["preferences_pct_95ci"] = {
                k: boot([x[k] for x in comparisons]) for k in comparisons[0]
            }
        return report

    result = {"all": scores(rows)}
    for name in ("blind", "informed", "flow_blind"):
        result[name] = dict(Counter(r[name]["choice"] for r in rows))
    result["margin_cross_table"] = [
        [
            sum(
                r["blind"]["margin"] == i and r["informed"]["margin"] == j for r in rows
            )
            for j in range(3)
        ]
        for i in range(3)
    ]
    result["by_direction"] = {
        label: scores([r for r in rows if label == r["command"]])
        for label in DIRECTIONS
    }
    result["flow_direction_missed"] = scores(
        [r for r in rows if not recovered(r, "flow_blind")]
    )
    result["vision_direction_matched"] = scores(
        [r for r in rows if recovered(r, "blind")]
    )
    result["informed_substantial"] = scores(
        [r for r in rows if r["informed"]["margin"] == 2]
    )
    result["flow_recovered_candidates"] = dict(
        Counter(r["flow_each"].count(r["command"]) for r in rows)
    )
    result["vision_minus_flow_direction_pp"] = boot(
        [int(recovered(r, "blind")) - int(recovered(r, "flow_blind")) for r in rows]
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("packets", type=Path)
    cli.add_argument("--flow-only", action="store_true")
    args = cli.parse_args()
    folder = args.packets
    key = json.loads((folder / "key64.json").read_text())
    bank = json.loads((args.data / "bank64.json").read_text())
    signals = flows(key, folder)
    (folder / "flow64.json").write_text(json.dumps(signals) + "\n")
    if not args.flow_only:
        all_rows = collect(bank, key, signals, folder)
        (folder / "observations64.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in all_rows)
        )
        (folder / "results64.json").write_text(
            json.dumps(summarize(all_rows), indent=2) + "\n"
        )
