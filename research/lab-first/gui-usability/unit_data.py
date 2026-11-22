"""Find short, first-click tasks in published UI-TARS screen recordings."""

import json
import random
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

DATA = Path("devunit.jsonl")
ARCHIVE = Path("unit.zip")
ROOT = "WebDevJudgeUnit_test/"
CLICK = re.compile(
    r"pyautogui\.click\((\d+(?:\.\d+)?), (\d+(?:\.\d+)?), button='left'\)"
)


def get_cases():
    cases = []
    stats = Counter()
    with ZipFile(ARCHIVE) as z:
        files = set(z.namelist())
        for line in DATA.read_text().splitlines():
            item = json.loads(line)
            path = f"{ROOT}{item['web_id']}/task_{item['task_id']}/"
            trail = json.loads(z.read(path + "messages.json"))
            expected = item["expected"]
            task = item["task"]
            click = CLICK.fullmatch(trail["codes"][0].strip())
            stats["all"] += 1
            if not click:
                continue
            stats["first_click"] += 1
            images = [path + f"screenshots/screenshot_{i:03d}.png" for i in (1, 2)]
            if not all(k in files for k in images):
                continue
            stats["frames"] += 1
            if not task.lower().startswith(
                ("click", "press", "tap", "select", "toggle", "open")
            ):
                continue
            stats["simple_verb"] += 1
            if (
                len(task.split()) > 16
                or len(expected.split()) > 28
                or " then " in task.lower()
            ):
                continue
            stats["short"] += 1
            if item["web_id"] in ("web_0", "web_1", "web_74"):
                continue
            cases.append(
                {
                    "web": item["web_id"],
                    "task_id": item["task_id"],
                    "agent": trail["final_result"],
                    "label": item["label"],
                    "task": task,
                    "expected": expected,
                    "paths": images,
                    "xy": [float(v) for v in click.groups()],
                    "n_actions": len(trail["codes"]) - 1,
                }
            )
    print(stats)
    sites = sorted({r["web"] for r in cases})
    rng = random.Random(52191)
    rng.shuffle(sites)
    train = set(sites[: len(sites) // 2])
    rng.shuffle(cases)
    for i, r in enumerate(cases):
        r["split"] = "train" if r["web"] in train else "test"
        r["question"] = i + 1
    print(len(sites), len(cases), Counter(r["split"] for r in cases))
    return cases


if __name__ == "__main__":
    cases = get_cases()
    Path("unit_cases.json").write_text(json.dumps(cases))
