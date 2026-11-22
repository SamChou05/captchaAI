"""Read a fixed household subset through resources linked by the official public preview."""

import hashlib
import json
import re
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

VIEW = "https://aspis.cmpt.sfu.ca/artiverse_viewer/"
CATEGORIES = ["wall_cabinet", "sink_cabinet", "refrigerator", "door", "chest_of_drawers", "storage_chest"]
PER_CATEGORY = 16
WORK = Path(".work")
LOCAL = threading.local()


def fetch(addr, cap, partial=False, tail=False):
    assert addr.startswith(VIEW)
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    headers = {"Range": f"bytes=0-{cap - 1}"} if partial else {}
    if tail:
        headers = {"Range": f"bytes=-{cap}"}
    with LOCAL.session.get(addr, headers=headers, timeout=65, stream=True) as res:
        res.raise_for_status()
        raw = res.raw.read(cap if partial else cap + 1, decode_content=True)
        assert len(raw) <= cap
        length = res.headers.get("content-range", "").split("/")[-1]
        n = int(length) if length.isdigit() else int(res.headers.get("content-length", len(raw)))
        return raw, n


def readjson(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build_roster():
    source = Path("roster.json")
    if source.exists():
        return readjson(source)
    groups = []
    for cat in CATEGORIES:
        path = WORK / f"index_{cat}.json"
        if not path.exists():
            entries = []
            while True:
                page = VIEW + f"api/models?category={cat}&limit=200&offset={len(entries)}"
                reply = json.loads(fetch(page, 1024 * 1024)[0])
                entries += reply["items"]
                if len(entries) >= reply["total"]:
                    break
                assert reply["items"]
            write(path, entries)
        rows = readjson(path)
        group = [f"{r['category']}/{r['source']}/{r['model_id']}" for r in rows]
        group.sort(key=lambda v: digest(("artiverse2026:" + v).encode()))
        groups.append(group[:PER_CATEGORY])
    roster = [key for block in zip(*groups, strict=True) for key in block]
    write(source, roster)
    return roster


def section(text, key):
    match = re.search(r'"' + key + r'"\s*:\s*', text)
    if not match:
        return None
    try:
        return json.JSONDecoder().raw_decode(text, match.end())[0]
    except json.JSONDecodeError:
        return None


def motion_history(data):
    if not data:
        return []
    selected = []
    for a in data.get("attempts", []):
        row = {k: a[k] for k in ("time", "isCorrected", "required_postcorrection") if k in a}
        # Record field names solely to audit whether old parameters exist.
        row["fields"] = sorted(set(a) - {"workerId", "dbId", "exportingTimestamp"})
        selected.append(row)
    return selected


def get(job):
    uid, key = job
    folder = WORK / "models" / uid
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "asset.json"
    if record.exists():
        row = readjson(record)
        assert row["key"] == key
    else:
        data = json.loads(fetch(VIEW + "api/models/" + key, 1024 * 1024)[0])
        row = dict(
            id=uid,
            key=key,
            parts=[dict(pid=p["pid"], label=p["label"]) for p in data["parts"]],
            joints=data["articulations"],
            urls={
                k: VIEW + data[k].lstrip("/")
                for k in ("segmented_glb_url", "articulations_url", "urdf_url", "metadata_url")
                if data.get(k)
            },
        )
        row["verification"] = motion_history((data.get("metadata_snippet") or {}).get("motion_verification"))
        write(record, row)
    if "correction" not in row:
        raw, ln = (
            fetch(row["urls"]["metadata_url"], 32768, True) if row["urls"].get("metadata_url") else (b"", 0)
        )
        text = raw.decode("utf8", errors="replace")
        m = section(text, "motion_correction")
        row["correction"] = motion_history(m)
        row["metadata_partial"] = len(raw) < ln
        row["correction_field_found"] = m is not None
        row["preprocess"] = motion_history(section(text, "motion_preprocess"))
        write(record, row)
    if not row["correction_field_found"] and row["metadata_partial"] and not row.get("tail_checked"):
        raw, ln = fetch(row["urls"]["metadata_url"], 32768, True, tail=True)
        text = raw.decode("utf8", errors="replace")
        m = section(text, "motion_correction")
        row["correction"] = motion_history(m)
        row["correction_field_found"] = m is not None
        row["preprocess"] = motion_history(section(text, "motion_preprocess"))
        row["tail_checked"] = True
        write(record, row)
    path = folder / "gltf.json"
    if not path.exists():
        url = row["urls"]["segmented_glb_url"]
        data, ln = fetch(url, 98304, True)
        assert data[:4] == b"glTF" and data[16:20] == b"JSON"
        size = struct.unpack_from("<I", data, 12)[0] + 20
        if size > 512 * 1024:
            raise ValueError("header too large")
        if len(data) < size:
            data, _ = fetch(url, size, True)
        header = json.loads(data[20:size])
        assert header["nodes"] and header["meshes"]
        # Geometry only. Exclude all joint information from the predictor.
        write(path, {k: header[k] for k in ("nodes", "scenes", "meshes", "accessors")})
        row["glb_size"] = ln
        row["header_bytes"] = size
        write(record, row)
    dest = folder / "model.glb"
    if "--meshes" in sys.argv and row["glb_size"] <= 1600000 and not dest.exists():
        data, _ = fetch(row["urls"]["segmented_glb_url"], 1600000)
        assert len(data) == row["glb_size"]
        dest.write_bytes(data)
    return uid


def main():
    WORK.mkdir(exist_ok=True)
    roster = build_roster()
    errors = {}
    with ThreadPoolExecutor(3) as pool:
        futures = {pool.submit(get, (f"A{i + 1:03d}", key)): key for i, key in enumerate(roster)}
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except (requests.RequestException, ValueError, KeyError, AssertionError) as exc:
                errors[futures[future]] = str(exc)
    write(WORK / "fetch_errors.json", errors)
    print("incomplete", len(errors), flush=True)
    if errors:
        raise RuntimeError("Incomplete asset downloads. See .work/fetch_errors.json")


if __name__ == "__main__":
    main()
