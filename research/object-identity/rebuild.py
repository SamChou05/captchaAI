"""Recreate blinded packets from the public image parquet and responses.csv."""

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

import polars as pl
from PIL import Image


def rebuild(parquet, destination):
    packets = defaultdict(list)
    with Path(__file__).with_name("responses.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["phase"], row["observer"], int(row["page"])
            packets[key].append(row)
    trials = (
        pl.scan_parquet(parquet)
        .filter(pl.col("dataset") == "shapenet")
        .select("trial", "images")
        .collect()
    )
    source = dict(trials.iter_rows())
    for (phase, observer, page), rows in packets.items():
        if phase == "sheet":
            assert len(rows) == 4
            side = 256
            sheet = Image.new("RGB", (776, 1036), (128, 128, 128))
        else:
            assert phase == "single" and len(rows) == 1
            side = 512
            sheet = Image.new("RGB", (1024, 1024), "white")
        for row in rows:
            y = (int(row["row"]) - 1) * 260
            locations = (
                [(0, y), (260, y), (520, y)]
                if phase == "sheet"
                else [(0, 0), (512, 0), (256, 512)]
            )
            for index, xy in zip(row["order"], locations):
                raw = source[row["trial"]][int(index)]["bytes"]
                with Image.open(io.BytesIO(raw)) as original:
                    resize = original.convert("RGB").resize(
                        (side, side), Image.Resampling.LANCZOS
                    )
                    sheet.paste(resize, xy)
        folder = destination / (phase + observer)
        folder.mkdir(parents=True, exist_ok=True)
        sheet.save(folder / f"{page:02}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    rebuild(args.parquet, args.destination)
