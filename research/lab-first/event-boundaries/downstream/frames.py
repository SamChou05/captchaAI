import cv2
import numpy as np
from PIL import Image, ImageDraw

WINDOW = 2.4
COUNT = 6


def frames(path, questions, count=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = count or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert size > 0 and fps > 0
    last = (size - 1) / fps
    starts = np.linspace(0, last - WINDOW, COUNT)
    windows = [(t, t + WINDOW) for t in starts]
    windows.append((0.25 * last, 0.75 * last))
    for item in questions:
        a, b = item["spans"][0]
        windows.extend([(a, min(last, a + WINDOW)), (a, b)])
    ids = np.rint(np.clip(windows, 0, last) * fps).astype(int)
    want = set(ids.ravel())
    images = {}
    read = 0
    for frame in range(size):
        if not cap.grab():
            break
        read += 1
        if frame not in want:
            continue
        ok, rgb = cap.retrieve()
        if ok:
            im = Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
            images[frame] = im.resize((256, 192), Image.Resampling.LANCZOS)
    cap.release()
    if 0 < read < size and count is None:
        return frames(path, questions, count=read)
    if set(images) != want:
        raise ValueError("incomplete frame decode")
    windows = []
    diff = []
    for a, b in ids:
        panel = Image.new("RGB", (512, 192))
        panel.paste(images[a], (0, 0))
        panel.paste(images[b], (256, 0))
        windows.append(panel)
        diff.append(
            float(
                np.abs(
                    np.asarray(images[a], dtype=float) - np.asarray(images[b])
                ).mean()
            )
        )
    sheet = Image.new("RGB", (416, 768), "white")
    canvas = ImageDraw.Draw(sheet)
    for k, panel in enumerate(windows[:COUNT]):
        sheet.paste(panel.resize((384, 128), Image.Resampling.LANCZOS), (32, k * 128))
        canvas.text((6, 51 + k * 128), str(k + 1), fill="black", font_size=24)
    return (
        windows,
        sheet,
        {
            "fps": float(fps),
            "frames": size,
            "start": starts.tolist(),
            "motion": diff[:COUNT],
        },
    )
