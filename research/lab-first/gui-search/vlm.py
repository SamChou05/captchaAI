"""Zero-shot text-target timing and grounding on official SeekUI test targets."""

import base64
import http.client
import json
from pathlib import Path


def predict(path, target):
    text = (
        f"A typical adult reads the search cue {target!r}, then sees the screenshot "
        "for the first time, with their gaze at the center. How many seconds will "
        "it take them to find that target and press space? Consider the target's "
        "size, position, salience and similar distractors. Also locate the target. "
        "Output [seconds, x, y] with time in seconds to one decimal place "
        "and target center coordinates as integers normalized to 0–1000."
    )
    url = (
        "data:image/"
        + ("png" if path.suffix == ".png" else "jpeg")
        + ";base64,"
        + base64.b64encode(path.read_bytes()).decode()
    )
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": text},
    ]
    payload = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 24,
        "temperature": 0,
        "cache_prompt": False,
        "grammar": 'root ::= "[" [0-9] [0-9]? "." [0-9] ", " num ", " num "]"\nnum ::= "1000" | "0" | [1-9] [0-9]? [0-9]?',
    }
    conn = http.client.HTTPConnection("127.0.0.1", 23563, timeout=180)
    conn.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(payload),
        {"Content-Type": "application/json"},
    )
    response = json.load(conn.getresponse())
    conn.close()
    return json.loads(response["choices"][0]["message"]["content"])


if __name__ == "__main__":
    seen = set()
    images = {p.stem: p for p in Path("data/vsgui10k-images").iterdir()}
    path = Path("vlm.jsonl")
    if path.exists():
        seen = {
            (r["image"], r["id"])
            for r in map(json.loads, path.read_text().splitlines())
        }
    with path.open("a") as out:
        for row in json.loads(Path("pred.json").read_text()):
            item = (Path(row["image"]).stem, row["target_id"][4:])
            if item in seen or item[0] not in images:
                continue
            seen.add(item)
            response = predict(images[item[0]], row["target"])
            print(
                json.dumps({"image": item[0], "id": item[1], "answer": response}),
                file=out,
                flush=True,
            )
