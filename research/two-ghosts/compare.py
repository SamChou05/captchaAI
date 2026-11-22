"""Score the fixed comparison and optionally regenerate the synthetic study images."""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent


def render(rows, generator, destination):
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    sys.path.insert(0, str(generator.resolve()))
    from audit import generate

    for mode in ("ordered", "temporal"):
        (destination / mode).mkdir(parents=True, exist_ok=True)
    previous = None
    for row in sorted(rows, key=lambda r: r["seed"]):
        if row["seed"] != previous:
            bank = generate(int(row["seed"]))
            previous = row["seed"]
        frames = bank[f"{row['tier']}_{row['cutoff']}_{row['answer']}"]
        n, height, width = frames.shape
        grid = frames.reshape(n // 5, 5, height, width).transpose(0, 2, 1, 3)
        name = row["trial"] + ".png"
        Image.fromarray(grid.reshape(-1, 5 * width)).save(
            destination / "ordered" / name
        )

        # Collapse the same clip into a map of local agreement between adjacent frames.
        pixels = frames.astype(np.float64)
        pixels = (pixels - pixels.mean()) / pixels.std()
        maps = []
        for offset in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            shifted = np.roll(pixels[1:], offset, axis=(1, 2))
            covariance = (pixels[:-1] * shifted).mean(axis=0)
            maps.append(gaussian_filter(covariance, sigma=1.5))
        intensity = np.clip(np.max(maps, axis=0) / 0.6, 0, 1)
        summary = Image.fromarray((255 * intensity).astype("uint8"))
        summary.resize((width * 3, height * 3)).save(destination / "temporal" / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=Path, help="extracted study directory")
    parser.add_argument("--output", type=Path, help="folder for regenerated packets")
    args = parser.parse_args()
    if bool(args.generator) != bool(args.output):
        parser.error("Supply both --generator and --output to render the packets.")
    with (HERE / "observations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["trial"] for r in rows}) == 36
    for mode in ("ordered", "temporal"):
        correct = sum(r[mode + "_choice"] == r["answer"] for r in rows)
        print(f"{mode}: {correct}/{len(rows)}")
    if args.generator:
        render(rows, args.generator, args.output)


if __name__ == "__main__":
    main()
