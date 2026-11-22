"""Label completion without access to button-press times. Requires OpenCV."""

import base64
import http.client
import json
import sys
from pathlib import Path

import cv2

END = 168  # t=5.6s. All dashboards loaded, before navigation to another tab.
INSTRUCTIONS = {
    "prefix": (
        "A website is loading. The images show an earlier view and the current view, "
        "in that order. A viewer was instructed to press the spacebar when the "
        "website has loaded. Is the dashboard in the CURRENT view visibly finished "
        "loading, with its main content rendered? Answer yes or no."
    ),
    "reference": (
        "A website is loading. The first image shows the CURRENT view. The second shows "
        "the same dashboard AFTER it has finished loading. A viewer was instructed to "
        "press the spacebar when the website has loaded. Is the dashboard in the FIRST "
        "view visibly finished loading, with its main content rendered? Answer yes or no."
    ),
}
REVISED = (
    "The FIRST image is the target dashboard with all widgets loaded. Compare the SECOND "
    "image with that target. Does the SECOND already show the target's main content, "
    "including its charts, values and any large photograph? Answer no if it is blank, "
    "contains placeholders instead of that content, or is missing a main widget. "
    "Ignore tiny rendering differences. Answer yes or no about the SECOND image."
)


def read_clip(video):
    cap = cv2.VideoCapture(f"video{video}.mp4")
    assert cap.get(cv2.CAP_PROP_FPS) == 30
    frames = []
    for index in range(END + 1):
        ok, frame = cap.read()
        assert ok, (video, index)
        height, width = frame.shape[:2]
        frames.append(
            cv2.resize(
                frame, (768, round(height * 768 / width)), interpolation=cv2.INTER_AREA
            )
        )
    cap.release()
    return frames


def query(port, instruction, frames, options=("yes", "no")):
    content = [{"type": "text", "text": instruction}]
    for frame in frames:
        ok, png = cv2.imencode(".png", frame)
        assert ok
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    payload = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "cache_prompt": False,
        "max_tokens": 8,
        "grammar": "root ::= " + " | ".join(json.dumps(x) for x in options),
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    conn.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(payload),
        {"Content-Type": "application/json"},
    )
    data = json.load(conn.getresponse())
    conn.close()
    assert "choices" in data, data
    answer = data["choices"][0]["message"]["content"].strip()
    assert answer in options, answer
    return answer


def predict(port, frames, mode, instruction):
    replies = {}

    def observe(index):
        if mode == "prefix":
            indices = [max(0, index - 12), index]
        elif mode == "revised":
            indices = [END, index]
        else:
            indices = [index, END]
        answer = query(port, instruction, [frames[k] for k in indices])
        replies[index] = answer
        return answer == "yes"

    stop = None
    if mode == "prefix":
        for index in range(0, END + 1, 6):
            if observe(index) and replies.get(index - 6) == "yes":
                stop = index
                break
    elif observe(END):
        low, high = -1, END
        while high - low > 1:
            middle = (low + high) // 2
            if observe(middle):
                high = middle
            else:
                low = middle
        stop = high
    return stop, replies


def run(name, port):
    output = Path(f"{name}.jsonl")
    prompts = {"revised": REVISED} if name.endswith("_revised") else INSTRUCTIONS
    with output.open("w") as stream:
        for video in range(1, 7):
            frames = read_clip(video)
            for mode, instruction in prompts.items():
                stop, replies = predict(port, frames, mode, instruction)
                row = {"video": video, "mode": mode, "frame": stop, "replies": replies}
                print(json.dumps(row), file=stream, flush=True)
                print(video, mode, stop, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
