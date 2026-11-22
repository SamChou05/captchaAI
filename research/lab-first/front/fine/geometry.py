"""Score upright rendering geometry without pose annotations."""

from pathlib import Path

import cv2
import numpy as np


def line_score(gray, detector):
    lines = detector.detect(gray)[0]
    if lines is None:
        return 0.0
    x1, y1, x2, y2 = lines.reshape(-1, 4).T
    dx, dy = np.abs(x1 - x2), np.abs(y1 - y2)
    length2 = dx**2 + dy**2
    angle = np.degrees(np.arctan2(dy, dx))
    weights = length2 * (length2 > 15**2) * (angle < 25)
    return float(np.dot(weights, np.exp(-0.5 * angle**2)) / (1e-9 + weights.sum()))


def view_features(path, detector):
    image = cv2.imread(str(path))
    assert image.shape == (384, 384, 3)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    visible = cv2.min(cv2.min(image[:, :, 0], image[:, :, 1]), image[:, :, 2]) < 245
    features = []
    for contrast in [visible.astype(np.float32), (255 - gray).astype(np.float32) / 255]:
        small = cv2.resize(contrast, (96, 96), interpolation=cv2.INTER_AREA)
        features.append(small)
    return features, line_score(gray, detector), visible.sum()


def mirror_score(images):
    # Single view score ranges from -1 (no overlap) to 0 (perfect overlap).
    reflected = images[:, :, ::-1]
    return -np.abs(images - reflected).sum((1, 2)) / (2 * images.sum((1, 2)) + 1e-9)


def ring_score(images):
    # Minimize total squared reflection residual across the ring. Both sum of
    # squares terms are constant across axes, leaving just a dot product.
    reflected = images[:, :, ::-1].copy()
    similarity = images.reshape(36, -1) @ reflected.reshape(36, -1).T
    k = np.arange(36)
    return np.array([similarity[k, (axis - k) % 36].sum() for axis in range(36)])


def main():
    cv2.setNumThreads(1)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    output = Path("geometry")
    output.mkdir(exist_ok=True)
    for folder in sorted(Path("ring").iterdir()):
        path = output / (folder.name + ".npz")
        if path.exists() or not (folder / "35.png").exists():
            continue
        features, lines, visible = zip(
            *(view_features(folder / f"{k}.png", detector) for k in range(36))
        )
        features = np.array(features)
        silhouette = mirror_score(features[:, 0])
        gray = mirror_score(features[:, 1])
        ring = ring_score(features[:, 0])
        np.savez_compressed(
            path,
            silhouette=silhouette,
            gray=gray,
            lines=lines,
            ring=ring,
            visible=visible,
        )


if __name__ == "__main__":
    main()
