"""Fetch the pinned primary releases into scratch storage. Keep numerical data only."""

import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

SOURCES = {
    "global": (
        "williambotticelli-wells/GlobalTap",
        "9759efa3874cb9d3cf90249244d15df24495fb24",
    ),
    "btann": (
        "CPJKU/beat_this_annotations",
        "fd9fcc0896cb78730bae735102c8753ef3a3badd",
    ),
    "tc": ("chordify/tapcorrect", "cd72401f27eb9f0935e8bbe1a06db91d065ffe23"),
}


def load(key, local):
    repo, rev = SOURCES[key]
    if local:
        raw = (local / (key + ".zip")).read_bytes()
    else:
        with urlopen(f"https://codeload.github.com/{repo}/zip/{rev}", timeout=90) as r:
            raw = r.read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    assert z.comment.decode() == rev
    return z


def main(dest, local):
    dest.mkdir(exist_ok=True, parents=True)
    with load("global", local) as z:
        for key in z.namelist():
            filename = key.split("/", 1)[1]
            if not (
                filename.startswith(
                    ("data/annotations/", "data/stage_inputs/", "data/taps/")
                )
                or filename
                in (
                    "config/gt_source_map_canonical240.json",
                    "data/stimuli_index_globalmood200.csv",
                    "LICENSE",
                )
            ):
                continue
            if filename.endswith("/"):
                continue
            out = dest / "GlobalTap-main" / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(key))
    for key in ("btann", "tc"):
        with (
            load(key, local) as z,
            zipfile.ZipFile(
                dest / (key + ".zip"), "w", compression=zipfile.ZIP_DEFLATED
            ) as out,
        ):
            for path in z.namelist():
                if (
                    path.endswith(".beats")
                    or ("dataset/csv/" in path and path.endswith(".csv"))
                    or "LICENSE" in path
                ):
                    out.writestr(path, z.read(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--local", type=Path)
    main(**vars(ap.parse_args()))
