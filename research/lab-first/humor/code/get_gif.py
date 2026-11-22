import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from semeval import DATA, sample


def group_gif(d):
    from semeval import group

    d = d.copy()
    d["headline"] = d.prompt
    return group(d)


def packet():
    all = pd.read_csv(DATA, keep_default_na=False)
    all = all.sort_values("date", kind="stable")
    out = []
    for name in ("b1", "b2"):
        vals = all[all.task == name]
        groups = group_gif(vals)
        for k, sign in sample(groups):
            a, b = k[2:][::sign]
            ref = vals[vals.prompt_id == k[0]].iloc[0]
            out.append(
                {
                    "question": len(out),
                    "task": name,
                    "ctx": ref.prompt,
                    "a": a,
                    "b": b,
                    "url": ref.url,
                }
            )
    return out


def download(task):
    folder = Path("gifs")
    target = folder / f"{task['question']:03d}.jpg"
    if target.exists():
        return True
    try:
        r = requests.get(task["url"], timeout=20)
        r.raise_for_status()
        gif = Image.open(io.BytesIO(r.content))
        frames = [0, gif.n_frames // 2, gif.n_frames - 1]
        im = Image.new("RGB", (600, 172), "white")
        for i, k in enumerate(frames):
            gif.seek(k)
            shot = gif.convert("RGB")
            shot.thumbnail((200, 172))
            im.paste(shot, (200 * i, 0))
        im.save(target, quality=92)
        return True
    except (requests.RequestException, OSError, ValueError) as err:
        print(type(err).__name__)
        return False


if __name__ == "__main__":
    ds = packet()
    Path("gifs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        found = list(pool.map(download, ds))
    saved = [d for d, ok in zip(ds, found) if ok]
    Path("gif_blind.json").write_text(json.dumps(saved))
    print("found", len(saved), len(ds))
