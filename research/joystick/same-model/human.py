"""Score completed, consented Wan Duet exports against the frozen 64-pair benchmark."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ACTIONS = {"turn_left": "L", "turn_right": "R", "tilt_up": "U", "tilt_down": "D"}
VOTES = {"left": 1, "A": 1, "right": -1, "B": -1}
KINDS = {"choice", "unsure", "skipped", "interrupted", "media_error"}


def read(paths, key):
    participants = set()
    catalogs = set()
    packets = {}
    records = {"blind": [], "informed": []}
    per_action = defaultdict(list)
    for code, item in sorted(key.items()):
        per_action[item["command"]].append(code)
    expected = {
        code: i // 2 for codes in per_action.values() for i, code in enumerate(codes)
    }
    for path in paths:
        data = json.loads(path.read_text())
        if (
            data.get("consent") is not True
            or data.get("study") != "joystick-duet-wan-v1"
        ):
            raise ValueError("Expect a consented Wan duet export")
        token = data["participantToken"]
        if not token or token in participants:
            raise ValueError("Missing or duplicate participant token")
        participants.add(token)
        catalogs.add(data["catalog"])
        arm, packet = data["arm"], data["packet"]
        rows = data["records"]
        if len(rows) != 8 or len({r["id"] for r in rows}) != 8:
            raise ValueError("Expected eight distinct pairs per export")
        for i, r in enumerate(rows, 1):
            code = r["id"]
            if i != r["trial"] or expected[code] != packet or r["outcome"] not in KINDS:
                raise ValueError("Inconsistent trial order, assignment or outcome")
            if ACTIONS[r["requestedAction"]] != key[code]["command"]:
                raise ValueError("Command does not match the frozen pair")
            if r["outcome"] == "choice":
                valid = {"left", "right", "tie"}
                if arm == "informed":
                    valid.add("neither")
                if r["originalSource"] not in valid or (
                    arm == "blind" and r["perceivedAction"] not in ACTIONS
                ):
                    raise ValueError("Missing response on answered trial")
            packets[code] = packet
            records[arm].append(r)
    if len(catalogs) != 1:
        raise ValueError("Score each build of the pilot separately")
    return records, packets


def answer(r):
    return VOTES.get(r["originalSource"], 0) if r["outcome"] == "choice" else 0


def agrees(r):
    return r["outcome"] == "choice" and r["perceivedAction"] == r["requestedAction"]


def summary(rows, blind):
    answered = [r for r in rows if r["outcome"] == "choice"]

    def median(values):
        v = [x for x in values if x is not None]
        return float(np.median(v)) if v else None

    return {
        "assigned_in_exports": len(rows),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "choices": dict(Counter(r["originalSource"] for r in answered)),
        "command_matches": sum(agrees(r) for r in rows) if blind else None,
        "matches_without_replay": sum(agrees(r) and r["replayCount"] == 0 for r in rows)
        if blind
        else None,
        "used_replay": sum(r["replayCount"] > 0 for r in rows),
        "median_prompt_to_end_ms": median(r["elapsedMs"] for r in rows),
        "median_play_to_answer_ms": median(
            r["elapsedMs"] - r["promptToPlayMs"]
            for r in answered
            if r["promptToPlayMs"] is not None
        ),
        "median_answer_after_playback_ms": median(r["responseMs"] for r in answered),
    }


def reference_choices(key):
    return {
        "short_flow": VOTES.get(key["command_flow_blind"], 0),
        "full_flow": VOTES.get(key["command_flow_informed"], 0),
        "blind_model": VOTES.get(key["blind"]["choice"], 0),
        "informed_model": VOTES.get(key["informed"]["choice"], 0),
    }


def features(movie, command):
    # For each duration keep signed displacement along the requested direction,
    # sideways leakage, and the magnitude regardless of direction.
    j = "LRUD".index(command)
    z = []
    for arm in ("blind", "informed"):
        a, b = np.asarray(movie[arm])
        other = 2 if j < 2 else 0
        z.extend(
            (
                a[j] - b[j],
                abs(a[other]) - abs(b[other]),
                np.linalg.norm(a[::2]) - np.linalg.norm(b[::2]),
            )
        )
    return z


def learn(key, flow, packets, blind, gold, budget=16):
    """Train on one decisive source choice per sampled scene, excluding the test packet."""
    pool = {k: [answer(v) for v in vals if answer(v)] for k, vals in blind.items()}
    x = {k: features(flow[k], v["command"]) for k, v in key.items()}
    rng = np.random.default_rng(26041)
    scores = {}
    names = ["human", "blind_model", "informed_model", "full_flow"]
    for packet in sorted(set(packets.values())):
        test = [k for k in gold if packets[k] == packet]
        train = [k for k in sorted(pool) if packets[k] != packet and pool[k]]
        if not test or len(train) < budget:
            continue
        votes = []
        test_x = np.array([x[k] for k in test])
        for _ in range(100):
            ids = rng.choice(train, size=budget, replace=False)
            choices = []
            for k in ids:
                auto = reference_choices(key[k])
                choices.append(
                    [
                        rng.choice(pool[k]),
                        auto["blind_model"],
                        auto["informed_model"],
                        auto["full_flow"],
                    ]
                )
            fit_x = np.array([x[k] for k in ids])
            scale = np.sqrt((fit_x**2).mean(0)).clip(1e-6)
            fit_x /= scale
            w = np.linalg.solve(
                fit_x.T @ fit_x + 10 * np.eye(len(scale)), fit_x.T @ choices
            )
            votes.append(np.sign((test_x / scale) @ w))
        for k, pred in zip(test, np.mean(votes, axis=0)):
            scores[k] = {
                name: (1 + float(v) * gold[k]) / 2 for name, v in zip(names, pred)
            }
            scores[k]["direct_full_flow"] = (
                1 + reference_choices(key[k])["full_flow"] * gold[k]
            ) / 2
    return scores


def interval(scores, pairs, groups, baseline):
    """Paired difference, resampling whole packets of people and scenes."""
    by_packet = defaultdict(list)
    for k in pairs:
        by_packet[groups[k]].append(scores[k]["human"] - scores[k][baseline])
    if len(by_packet) < 2:
        return None
    totals = np.array([sum(row) for row in by_packet.values()])
    counts = np.array([len(row) for row in by_packet.values()])
    size = len(counts)
    draws = np.random.default_rng(8493).integers(size, size=(5000, size))
    samples = totals[draws].sum(-1) / counts[draws].sum(-1)
    return {
        "mean_pp": 100 * totals.sum() / counts.sum(),
        "conditional_95_interval_pp": (
            100 * np.quantile(samples, [0.025, 0.975])
        ).tolist(),
    }


def measure(key, flow, records, packets):
    result = {}
    for arm, rows in records.items():
        first = [r for r in rows if r["trial"] == 1]
        result[arm] = {
            "sessions": len(first),
            "first_assigned": summary(first, arm == "blind"),
            "all": summary(rows, arm == "blind"),
        }
    blind = defaultdict(list)
    ratings = defaultdict(list)
    for r in records["blind"]:
        blind[r["id"]].append(r)
    for r in records["informed"]:
        if answer(r):
            ratings[r["id"]].append(answer(r))
    gold = {k: float(np.mean(v)) for k, v in ratings.items()}
    choices = {}
    for k in sorted(set(blind) & set(gold)):
        pred = reference_choices(key[k])
        fallback = pred["short_flow"]
        # Uncertain and nondecisive responses fall back to the same automatic rule.
        pred["human"] = np.mean([answer(r) or fallback for r in blind[k]])
        pred["matched_human"] = np.mean(
            [answer(r) if agrees(r) and answer(r) else fallback for r in blind[k]]
        )
        choices[k] = {
            method: (1 + value * gold[k]) / 2 for method, value in pred.items()
        }
    learned = learn(key, flow, packets, blind, gold)
    difficult = {
        k for k, v in key.items() if v["flow_blind"]["direction"] != v["command"]
    }
    for name, selected in [("all_pairs", set(key)), ("flow_missed_request", difficult)]:
        out = {"bank_pairs": len(selected)}
        result[name] = out
        for study, scores in [
            ("same_pair_selection", choices),
            ("new_scene_16_label_fit", learned),
        ]:
            usable = sorted(selected & set(scores))
            report = {
                "pairs": len(usable),
                "packets": len({packets[k] for k in usable}),
                "agreement": {},
            }
            if usable:
                for method in scores[usable[0]]:
                    report["agreement"][method] = float(
                        np.mean([scores[k][method] for k in usable])
                    )
                reference = (
                    "direct_full_flow"
                    if study == "new_scene_16_label_fit"
                    else "full_flow"
                )
                report["human_minus_direct_full_flow"] = interval(
                    scores, usable, packets, reference
                )
                report["human_minus_informed_model"] = interval(
                    scores, usable, packets, "informed_model"
                )
            out[study] = report
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions", nargs="+", type=Path)
    args = p.parse_args()
    key = {
        v["pair_id"]: v
        for v in map(
            json.loads, (HERE / "observations64.jsonl").read_text().splitlines()
        )
    }
    flow = json.loads((HERE / "flow64.json").read_text())
    records, packets = read(args.sessions, key)
    print(json.dumps(measure(key, flow, records, packets), indent=2))


if __name__ == "__main__":
    main()
