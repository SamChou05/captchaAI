"""Build a single offline HTML file from local MP4 manifests or the bundled pilot."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACTIONS = {
    "left",
    "right",
    "forward",
    "backward",
    "turn_left",
    "turn_right",
    "tilt_up",
    "tilt_down",
}
PREFIX = "globalThis.JoystickClips = "
CREDIT = "Includes WorldReward-Bench by Wang et al. (Apache 2.0), shortened to the first 32 frames, and original rendered camera controls."


def url(content, mime):
    return f"data:{mime};base64," + base64.b64encode(content).decode("ascii")


def js(value, indent=None):
    return json.dumps(value, ensure_ascii=True, indent=indent).replace("<", "\\u003c")


def read(path):
    data = path.read_text()
    if path.resolve() == HERE / "catalog.js":
        return json.JSONDecoder().raw_decode(data.removeprefix(PREFIX))[0]
    if path.suffix.lower() == ".jsonl":
        return [json.loads(row) for row in data.splitlines() if row.strip()]
    return json.loads(data)


def load(manifests):
    clips = []
    ids = set()
    for manifest in manifests:
        records = read(manifest)
        if not isinstance(records, list):
            raise ValueError(f"{manifest} needs an array of clip records")
        for r in records:
            c = {key: r[key] for key in ["id", "action", "scene", "kind"]}
            for key in ["id", "scene"]:
                if type(c[key]) is int:
                    c[key] = str(c[key])
            if any(not isinstance(v, str) or not v.strip() for v in c.values()):
                raise ValueError(f"Missing or empty field in {manifest}")
            if c["action"] not in ACTIONS or c["kind"] not in (
                "reference",
                "generated",
            ):
                raise ValueError(f"Unknown action or kind for {c['id']}")
            if c["id"] in ids:
                raise ValueError(f"Duplicate ID {c['id']}")
            ids.add(c["id"])
            path = manifest.parent / r["path"]
            if path.suffix.lower() != ".mp4" or not path.is_file():
                raise ValueError(f"Expected local MP4 at {path}")
            data = path.read_bytes()
            if b"ftyp" not in data[:96]:
                raise ValueError(f"Invalid MP4 header at {path}")
            h = hashlib.sha256(data).hexdigest()
            if "sha256" in r and h != r["sha256"]:
                raise ValueError(f"Unexpected media hash in {path}")
            c["sha256"] = h
            if "origin" in r:
                c["origin"] = r["origin"]
            clips.append((c, data))
    if not clips:
        raise ValueError("No clips")
    return clips


def catalog(clips, credit, embedded):
    info = [c for c, _ in clips]
    version = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    rows = []
    for c, data in clips:
        path = (
            url(data, "video/mp4") if embedded else "media/" + c["sha256"][:16] + ".mp4"
        )
        rows.append(dict(c, path=path))
    return (
        PREFIX
        + js(rows, indent=None if embedded else 2)
        + ";\n"
        + "globalThis.JoystickVersion = "
        + js(version)
        + ";\n"
        + "globalThis.JoystickCredits = "
        + js(credit)
        + ";\n"
    )


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_bytes(content)
    tmp.replace(path)


def build(output, clips, credit):
    page = (HERE / "index.html").read_text()
    before, _, tail = page.partition("<!-- DUET LINK -->")
    _, _, after = tail.partition("<!-- END DUET LINK -->")
    page = before + after if after else page
    tokens = {
        '<link rel="stylesheet" href="pilot.css" />': "<style>"
        + (HERE / "pilot.css").read_text()
        + "</style>",
        '<script src="catalog.js"></script>': "<script>"
        + catalog(clips, credit, True)
        + "</script>",
        '<script src="app.js"></script>': "<script>"
        + (HERE / "app.js").read_text()
        + "</script>",
        'url("font.woff2")': 'url("'
        + url((HERE / "font.woff2").read_bytes(), "font/woff2")
        + '")',
    }
    for token, value in tokens.items():
        if page.count(token) != 1:
            raise ValueError(f"Missing or duplicate template token {token}")
        page = page.replace(token, value)
    licenses = "\n".join(
        (HERE / name).read_text()
        for name in ("NOTICE.md", "Apache-2.0", "FONT-LICENSE")
    )
    page = page.replace(
        "</body>",
        '<script type="application/json" id="licenses">'
        + js(licenses)
        + "</script>\n</body>",
    )
    if output.resolve() == HERE / "index.html":
        raise ValueError("Choose an output separate from the template")
    write(output, page.encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "manifests",
        nargs="*",
        type=Path,
        help="JSON arrays or JSONL; paths relative to each manifest",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Standalone HTML with inline videos, font, code and licenses",
    )
    p.add_argument(
        "--install",
        action="store_true",
        help="Write local media and catalog.js beside index.html",
    )
    p.add_argument("--credit", help="Visible credit for a custom packet")
    args = p.parse_args()
    if not args.output and not args.install:
        p.error("Supply --output or --install")
    clips = load(args.manifests or [HERE / "catalog.js"])
    wr = any(
        c.get("origin", {}).get("dataset") == "CodeGoat24/WorldReward-Bench"
        for c, _ in clips
    )
    credit = args.credit or (
        CREDIT if wr else "Clips are supplied by the local study organizer."
    )
    if args.install:
        for c, data in clips:
            write(HERE / "media" / (c["sha256"][:16] + ".mp4"), data)
        write(HERE / "catalog.js", catalog(clips, credit, False).encode())
    if args.output:
        build(args.output, clips, credit)
    print(f"{len(clips)} clips, {sum(len(b) for _, b in clips):,} video bytes")


if __name__ == "__main__":
    main()
