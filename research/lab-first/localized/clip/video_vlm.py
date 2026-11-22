"""Use Qwen3.5-9B MLX in native video mode on eight ordered frames."""

from pathlib import Path
import json, re, subprocess, sys, time
from mlx_vlm import load, apply_chat_template, generate

ROOT = Path(__file__).resolve().parent
W = ROOT / ".work"
QUESTION = """Watch this short generated video. On the FINAL frame, identify the most conspicuous visible error (for example a distorted object, anatomy error, geometry error, impossible motion or physical inconsistency). Point at the center of that error. Return a JSON object with a short label and a point_2d [x,y]. Use coordinates in 0 to 1000 relative to frame width and height, with the origin at top left. Give a best guess even if uncertain."""


def encode(id):
    folder = W / "short"
    folder.mkdir(exist_ok=True)
    path = folder / (id + ".mp4")
    if not path.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-framerate",
                "5",
                "-i",
                str(W / "frames" / id / "%d.jpg"),
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            check=True,
        )
    return str(path)


def run():
    model, proc = load(sys.argv[1])
    ids = json.loads((W / "ids.json").read_text())
    dest = ROOT / "data/qwen.jsonl"
    seen = {q["id"] for q in map(json.loads, dest.open())} if dest.exists() else set()
    with dest.open("a") as f:
        for i, id in enumerate(ids):
            if id in seen:
                continue
            path = encode(id)
            opt = dict(video=path, enable_thinking=False, fps=5, max_pixels=131072)
            prompt = apply_chat_template(proc, model.config, QUESTION, **opt)
            start = time.perf_counter()
            result = generate(model, proc, prompt, max_tokens=80, temperature=0, **opt)
            dt = time.perf_counter() - start
            answer = result.text
            nums = re.findall(
                r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", answer
            )
            pt = [float(v) / 1000.0 for v in nums[-1]] if nums else None
            if pt and not all(0 <= v <= 1 for v in pt):
                pt = None
            record = dict(
                id=id,
                point=pt,
                raw=answer,
                seconds=round(dt, 3),
                tokens=result.prompt_tokens,
            )
            f.write(json.dumps(record) + "\n")
            f.flush()
            if i % 25 == 0:
                print(i, pt, result.prompt_tokens, round(dt, 3), flush=True)


if __name__ == "__main__":
    run()
