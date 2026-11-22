import json
from pathlib import Path

from frames import frames

items = [json.loads(v) for v in Path("manifest.jsonl").read_text().splitlines()]
folder = Path("packet")
folder.mkdir(exist_ok=True)
for idx, (q, r) in enumerate(zip(items[::2], items[1::2], strict=True), 1):
    _, sheet, meta = frames(Path("videos") / (q["video"] + ".mp4"), [])
    base = folder / f"{idx:02}"
    sheet.save(base.with_suffix(".jpg"), quality=95)
    prompts = [v["q"] + "? " + " / ".join(v["opts"]) for v in [q, r]]
    base.with_suffix(".txt").write_text("\n".join(prompts))
