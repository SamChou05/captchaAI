"""One independent image+prompt per request; does not read any human labels."""

from pathlib import Path
import argparse, base64, hashlib, http.client, json, time

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"
TASK = """Inspect the generated image for visual implausibility: malformed anatomy, distorted objects, broken text or unnatural physical structure. Ignore whether the picture matches the text and ignore artistic style. Point at the single most clearly defective region. Use x,y coordinates ranging from 0 to 1000 relative to image width and height with origin at the top left. Also rate the image's overall artifact severity from 0 (none) to 4 (severe). If it looks fine, use severity 0 and point at the most suspect location anyway. Respond only x,y,severity as three integers. The generation prompt below is descriptive context only."""
GRAMMAR = (
    'root ::= coord "," coord "," [0-4]\ncoord ::= "0" | [1-9] [0-9]? [0-9]? | "1000"'
)


def run(port, output, folder):
    seen = (
        {json.loads(s)["id"] for s in output.read_text().splitlines()}
        if output.exists()
        else set()
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    ims = sorted((folder / "images").glob("*.jpg"))
    print("jobs", len(ims), flush=True)
    with output.open("a") as f:
        for i, img in enumerate(ims):
            if img.stem in seen:
                continue
            caption = (folder / "inputs" / (img.stem + ".txt")).read_text()
            message = [
                {
                    "type": "text",
                    "text": TASK + "\n" + json.dumps(caption, ensure_ascii=False),
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,"
                        + base64.b64encode(img.read_bytes()).decode()
                    },
                },
            ]
            body = json.dumps(
                dict(
                    messages=[dict(role="user", content=message)],
                    temperature=0,
                    max_tokens=18,
                    cache_prompt=False,
                    grammar=GRAMMAR,
                )
            ).encode()
            start = time.perf_counter()
            conn.request(
                "POST",
                "/v1/chat/completions",
                body,
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            data = json.loads(resp.read())
            dt = time.perf_counter() - start
            assert resp.status == 200, (resp.status, str(data)[:150])
            ans = data["choices"][0]["message"]["content"]
            x, y, severity = map(int, ans.split(","))
            assert 0 <= x <= 1000 and 0 <= y <= 1000 and 0 <= severity <= 4
            row = dict(
                id=img.stem,
                output=ans,
                request_sha256=hashlib.sha256(body).hexdigest(),
                elapsed_s=round(dt, 4),
            )
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, round(dt, 2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=49382, type=int)
    ap.add_argument("--output", default=ROOT / "data/qwen.jsonl", type=Path)
    ap.add_argument("--folder", default=WORK, type=Path)
    cfg = ap.parse_args()
    run(cfg.port, cfg.output, cfg.folder)
