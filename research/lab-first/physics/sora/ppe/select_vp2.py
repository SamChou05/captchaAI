"""Select test pairs where both videos satisfy the official 64-frame minimum."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2


def main(root):
    groups = defaultdict(list)
    for text in (root / "blind_manifest.jsonl").read_text().splitlines():
        r = json.loads(text)
        if r["split"] != "test":
            continue
        path = root / "videos" / (r["id"] + ".mp4")
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if frames >= 64:
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            groups[r["pair"]].append(
                {"id": r["id"], "sha256": sha, "path": str(path), "pair": r["pair"]}
            )
    rows = [r for group in groups.values() if len(group) == 2 for r in group]
    assert len(rows) == 20
    Path("vp2_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
