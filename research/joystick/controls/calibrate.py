"""Calibrate eight-way command recognition on deterministic rendered clips."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CODES = {
    "sl": "left",
    "sr": "right",
    "yl": "turn_left",
    "yr": "turn_right",
    "f": "forward",
    "b": "backward",
    "pu": "tilt_up",
    "pd": "tilt_down",
}
PROMPT = """What did the camera do? Each row is a separate clip with six frames in time order from left to right. Choose the dominant camera movement, from the viewpoint of someone holding the camera. Judge each row independently.

- sl and sr mean slide sideways to the camera’s left or right.
- yl and yr mean turn the viewing direction left or right.
- f and b mean advance toward or retreat from the scene.
- pu and pd mean tilt the viewing direction upward or downward.

Give your best single choice even if unsure. View sheet_01.jpg through sheet_20.jpg in order, one whole image per call using view_image. Each sheet contains four rows. Record the four answers after viewing each sheet and before opening the next. Save 80 lines in answers.txt, in order, each containing only ID and code separated by one space. Verify the IDs and codes at completion. Use only these sheets, these instructions and your own visual judgment. Stay within this directory, without image processing, sources, other files, previous study information, feedback or assistance. Avoid inferring any global counts. Report the number of answers and any procedural or blinding issues, including whether prior context or item-level labels were visible.
"""


def manifest(source):
    rows = json.loads((source / "manifest.json").read_text())
    rows.sort(key=lambda r: r["id"])
    checks = json.loads((source / "verification.json").read_text())["sha256"]
    assert len(rows) == len({r["id"] for r in rows}) == 80
    for r in rows:
        assert (
            hashlib.sha256((source / r["path"]).read_bytes()).hexdigest()
            == checks[r["path"]]
        )
    return rows


def order(rows, reader):
    rng = random.Random(810529 + reader)
    mixed = sorted(rows, key=lambda x: x["id"])
    # Avoid two versions of one scene in the same sheet.
    for n in range(0, len(mixed), 4):
        choices = mixed[n:]
        rng.shuffle(choices)
        distinct = {}
        for item in choices:
            distinct.setdefault(item["scene"], item)
        if len(distinct) < 4:
            # Restart on a deterministic reshuffle if the final sheet cannot be filled.
            return order(rows, reader + 100)
        chosen = list(distinct.values())[:4]
        mixed[n:] = chosen + [x for x in choices if x not in chosen]
    return mixed


def packet(source, out, base=BASE):
    sys.path.insert(0, str(base / "readers"))
    from build import render

    rows = manifest(source)
    for num in [1, 2]:
        folder = out / f"reader{num}"
        folder.mkdir(parents=True)
        entries = order(rows, num)
        render(
            folder,
            [(f"Q{i:02d}", source / t["path"], 0) for i, t in enumerate(entries, 1)],
        )
        (folder / "instructions.md").write_text(PROMPT)
        print(folder, flush=True)


# Frozen judgments in presentation order, Q01 through Q80.
ARCHIVED = {
    1: """
sr pu pd sr pu yl pd sl b yl f yr sl pu sl pu pd sr pd sr
pd sr yr b sl sl f sl sr sr f pu sr yr f pu yl sl yr yl
b f yl yr yr pd pu pu yr yl f yr f sl sr sr pd pu b f
b yl yl pd pd pu b yr b sl yr b sl pd b b f yl yl f
""",
    2: """
yl f sr b yr sl yr pd yr sr yr b yl sr pu pd pd pd pu sl
pu f yl f sl yr yl pd yl sr pu pd yr yr f yl sr b yl sl
pu b sr pd f sl yl sr f sl pu b b f sr yl f pd pd sr
f sl sl sr b yr sl pu f pu pu sl sl pd b b yr pu b yr
""",
}
ORDER_HASH = {
    1: "1c1f43dd8efaa6cff817a6eceb8429bfc2699e741a7cc73ffb397f4b7a88644a",
    2: "2352a7a39b76f106e88a32bb85babb1635a6e7105abc036bd39095b4e190aa8c",
}
CORPUS_HASH = "c17704b348e198bc0e46136c17ed914c45027506997c881fb60cd01e067debbe"


def parse_answers(text):
    found = []
    for i, line in enumerate(text.splitlines(), 1):
        q, code = line.split()
        if q != f"Q{i:02d}" or code not in CODES:
            raise ValueError(f"Bad response {i}: {line}")
        found.append(code)
    if len(found) != 80:
        raise ValueError("Expected 80 responses")
    return found


def score(source, packets=None):
    rows = manifest(source)
    names = list(CODES.values())
    result = {r["id"]: {key: r[key] for key in ("id", "scene", "action")} for r in rows}
    firsts = {}
    for num in (1, 2):
        label = f"reader{num}"
        if packets is None:
            codes = ARCHIVED[num].split()
        else:
            codes = parse_answers((packets / label / "answers.txt").read_text())
        firsts[label] = []
        seen = set()
        sequence = order(rows, num)
        assert (
            hashlib.sha256(" ".join(r["id"] for r in sequence).encode()).hexdigest()
            == ORDER_HASH[num]
        )
        for row, code in zip(sequence, codes, strict=True):
            if row["scene"] not in seen:
                firsts[label].append(row["id"])
                seen.add(row["scene"])
            result[row["id"]][label] = CODES[code]

    sys.path.insert(0, str(BASE / "flow"))
    from baselines import REFERENCE, TOKENS, hard, references

    x, _, _, info = references(source)
    rev = {v: k for k, v in REFERENCE.items()}
    for (key, _, _), index in zip(info, hard(x.mean(1)), strict=True):
        word = TOKENS[index]
        result[key]["flow"] = rev.get(word, word)

    rows = sorted(result.values(), key=lambda r: (r["scene"], names.index(r["action"])))
    scenes = sorted({r["scene"] for r in rows})
    assert len(scenes) == 10 and len({(r["scene"], r["action"]) for r in rows}) == 80
    metrics = {}
    for label in ("reader1", "reader2", "flow"):
        cells = {s: 0 for s in scenes}
        matrix = {a: {b: 0 for b in names} for a in names}
        coarse = 0
        for r in rows:
            actual, pred = r["action"], r[label]
            cells[r["scene"]] += int(actual == pred)
            matrix[actual][pred] += 1
            coarse += int(actual.removeprefix("turn_") == pred.removeprefix("turn_"))
        metrics[label] = {
            "correct": sum(cells.values()),
            "coarse": coarse,
            "n": len(rows),
            "by_scene": cells,
            "matrix": matrix,
        }
        if label in firsts:
            first = [result[k] for k in firsts[label]]
            metrics[label]["first_scene_correct"] = sum(
                r["action"] == r[label] for r in first
            )
    checks = json.loads((source / "verification.json").read_text())["sha256"]
    corpus = hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest()
    return {
        "same_encoded_corpus": corpus == CORPUS_HASH,
        "corpus_sha256": corpus,
        "metrics": metrics,
        "reader_agreement": sum(r["reader1"] == r["reader2"] for r in rows),
        "trials": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Directory of verified MP4s and manifest")
    option = p.add_mutually_exclusive_group()
    option.add_argument(
        "--build-packets",
        type=Path,
        help="Write two shuffled packets to a fresh directory",
    )
    option.add_argument(
        "--read-packets", type=Path, help="Use answers.txt from the reader directories"
    )
    args = p.parse_args()
    if args.build_packets:
        packet(args.source, args.build_packets)
    else:
        print(json.dumps(score(args.source, args.read_packets), indent=2))
