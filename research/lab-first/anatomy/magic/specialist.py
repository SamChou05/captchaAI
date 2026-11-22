"""Run the released MagicAssessor template, storing only the parsed final label."""

import base64
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

WORK = Path(".work")
TAG = "L3: Hand Structure Deformity"
URL = "http://127.0.0.1:18476/v1/chat/completions"


def photo(path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def annotation(body):
    segment = body.split("</think>")[-1]
    for m in re.finditer(r'\{\s*"Whether Normal"', segment):
        try:
            out = json.JSONDecoder().raw_decode(segment[m.start() :])[0]
        except ValueError:
            continue
        return TAG in json.dumps(out, ensure_ascii=False)
    return None


def assess(job):
    row, prompt = job
    file = row["file"]
    content = [
        dict(type="image_url", image_url=dict(url=photo(WORK / "candidates" / file))),
        dict(type="text", text=prompt),
    ]
    data = dict(
        messages=[dict(role="user", content=content)], temperature=0, max_tokens=768
    )
    t = time.monotonic()
    res = requests.post(URL, json=data, timeout=600)
    res.raise_for_status()
    ans = res.json()
    generated = ans["choices"][0]["message"]["content"]
    label = annotation(generated)
    result = dict(
        file=file,
        hand=label,
        tokens=ans["usage"]["completion_tokens"],
        finish_reason=ans["choices"][0]["finish_reason"],
    )
    if label is None:
        # Retain only final taxonomy tags, to diagnose output format.
        result["tags"] = re.findall(
            r"L[23]: [A-Za-z -]+", generated.split("</think>")[-1]
        )
    print(file, label, result["tokens"], round(time.monotonic() - t, 1), flush=True)
    return result


def main(cohort, limit):
    prompt = (WORK / "prompt.txt").read_text()
    labels = {
        Path(r["images"]).name: r["prompt_ori"]
        for r in map(json.loads, (WORK / "test.jsonl").open())
    }
    rows = json.loads(Path(cohort).read_text())
    if limit:
        rows = rows[:limit]
    out = Path("specialist.jsonl")
    done = {r["file"] for r in map(json.loads, out.open())} if out.exists() else set()
    jobs = [
        (r, prompt.replace("{input_prompt}", labels[r["file"]]))
        for r in rows
        if r["file"] not in done
    ]
    with ThreadPoolExecutor(4) as pool, out.open("a") as f:
        futures = [pool.submit(assess, x) for x in jobs]
        for task in as_completed(futures):
            f.write(json.dumps(task.result()) + "\n")
            f.flush()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
