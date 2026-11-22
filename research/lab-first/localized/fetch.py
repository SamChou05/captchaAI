"""Download pinned inputs under .work with SHA-256 verification."""

import argparse, csv, hashlib, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / ".work"


def download(source, folder=WORK):
    dest = folder / source["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "800",
                source["url"],
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.rename(dest)
    with dest.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != source["sha256"]:
        raise ValueError(f"Checksum mismatch {dest}: {sha}")
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "groups",
        nargs="+",
        choices=["all", "cases", "pick", "verify", "features", "doctor", "qwen"],
    )
    args = ap.parse_args()
    files = json.loads((ROOT / "sources.json").read_text())
    cols = [
        "image_0_uid",
        "image_1_uid",
        "label_0",
        "label_1",
        "has_label",
        "model_0",
        "model_1",
    ]
    pairs = []
    for f in files:
        if "all" in args.groups or f["group"] in args.groups:
            path = download(f)
            if f["group"] == "pick":
                import pyarrow.parquet as pq

                # The 4.4 GB distribution includes images. Keep only the
                # identifiers and preference columns needed for the join.
                pairs.extend(pq.ParquetFile(path).read(columns=cols).to_pylist())
                path.unlink()
    if pairs:
        with (WORK / "picktest.csv").open("w", newline="") as s:
            w = csv.DictWriter(s, fieldnames=cols)
            w.writeheader()
            w.writerows(pairs)
    if "all" in args.groups or "cases" in args.groups:
        id = "24102023f317bc4ec9f4aa7bdbc088efd3c2cc36"
        url = (
            "https://huggingface.co/api/datasets/P1n3/SDG-30K/revision/"
            + id
            + "?blobs=true"
        )
        meta = json.loads(
            subprocess.check_output(["curl", "-fsSL", "--max-time", "90", url])
        )
        assert meta["sha"] == id
        (WORK / "sdg.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
