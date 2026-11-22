"""Score animal presence with the frozen Microsoft MegaDetector V6."""

import json
from pathlib import Path

import sparrow_engine as core


def main():
    names = json.loads(Path("keys.json").read_text())
    imgs = [Path("photos") / (r.split("/")[-1] + ".jpg") for r in names]
    model = "MDV6-yolov10-e"
    core.download_model(model)
    results = core.detect(imgs, model=model, threshold=0.0001)
    by_id = {Path(r.path).stem: r for r in results}
    score = []
    for file in imgs:
        det = by_id[file.stem].detections
        points = [d.confidence for d in det if d.label == "animal"]
        score.append(float(max(points, default=0)))
    assert max(score) > 0
    Path("detector.json").write_text(json.dumps(score))


if __name__ == "__main__":
    main()
