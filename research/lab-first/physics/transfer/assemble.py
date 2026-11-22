"""Assemble metadata, labels and normalized kernels from the two study cohorts."""

import csv
from pathlib import Path
import json, sys
import numpy as np


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def values(table, key):
    return np.array([r[key] for r in table])


def kernel(x):
    parts = np.split(x.astype(float), 3, axis=1)
    z = np.column_stack(
        [b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9) for b in parts]
    )
    return (z @ z.T / 3).astype("float32")


def family(gen):
    if gen.startswith("ltx_video"):
        return "ltx"
    if gen.startswith("stepvideo"):
        return "stepvideo"
    if gen.startswith("opensora"):
        return "opensora"
    if "cogvideo" in gen:
        return "cogvideo"
    if "wan" in gen:
        return "wan"
    if "videocrafter" in gen:
        return "videocrafter"
    return gen


def assemble(vp):
    vf = rows("data/manifest.jsonl")
    vp_rows = [
        dict(
            r,
            source=r["split"],
            prompt=r["caption"],
            pair=r["pair"] or r["id"],
            match="vp",
            tier=0,
            vq=np.nan,
            ta=r["sa"],
        )
        for r in rows(vp / "data/manifest.jsonl")
    ]
    assert not (set(values(vf, "prompt")) & set(values(vp_rows, "prompt")))
    vstudy = np.load(vp / "study.npz")
    assert np.array_equal(vstudy["id"], values(vp_rows, "id"))
    assert np.array_equal(vstudy["human_pc"], values(vp_rows, "pc"))
    rr = vf + vp_rows
    out = {
        k: values(rr, k)
        for k in (
            "id",
            "generator",
            "source",
            "pair",
            "match",
            "tier",
            "vq",
            "ta",
            "pc",
        )
    }
    dur = {x["id"]: x["frames"] / x["rate"] for x in json.load(open("timings.json"))}
    out["duration"] = np.array([dur.get(i, np.nan) for i in out["id"]])
    out["name"] = np.array([r.get("name", r["id"]) for r in rr])
    out["dataset"] = np.array(["vf"] * len(vf) + ["vp"] * len(vp_rows))
    out["family"] = np.array([family(k) for k in out["generator"]])
    assert len(set(out["id"])) == len(rr)
    for k in ("official_pc", "published_pc"):
        out[k] = np.concatenate([np.full(len(vf), np.nan), vstudy[k]])
    d = []
    for root, items in [(Path("."), vf), (vp, vp_rows)]:
        f = np.load(root / "dino.npz")
        by_id = dict(zip(f["id"], f["feature"]))
        assert set(by_id) == set(values(items, "id"))
        d.extend(by_id[r["id"]] for r in items)
    out["dino"] = kernel(np.stack(d))
    scores = {}
    maps = json.load(open("readers.json"))
    for c in "ab":
        with open(f"blind/{c}/answers.csv") as fd:
            a = list(csv.reader(fd))
        assert len(a) == 128 and {r[0] for r in a} == set(maps[c])
        for code, v in a:
            assert int(v) in range(1, 6)
            scores[maps[c][code]] = int(v)
    out["codex"] = np.r_[[scores[r["id"]] for r in vf], vstudy["codex_pc"]]
    if Path("qwen_pc.jsonl").exists():
        responses = rows("qwen_pc.jsonl")
        if len(responses) == len(vf):
            by_id = {r["id"]: r["p"] for r in responses}
            p = np.array([by_id[r["id"]] for r in vf])
            out["qwen_probs"] = np.vstack([p, vstudy["qwen_pc_dist"]])
            assert np.allclose(out["qwen_probs"].sum(1), 1)
            out["qwen"] = out["qwen_probs"] @ np.arange(1, 6)
    paths = [Path("pe") / (r["id"] + ".npz") for r in vf]
    paths.extend(vp / "pp" / (r["id"] + ".npz") for r in vp_rows)
    if all(x.exists() for x in paths):
        feats = []
        pred = []
        for path in paths:
            with np.load(path) as raw:
                assert int(raw["size"]) == 224 and len(raw["indices"]) == 8
                feats.append(raw["features"].ravel())
                pred.append(1.0 - float(raw["raw"].squeeze()))
        out["pe"] = kernel(np.stack(feats))
        out["phyprobe"] = np.array(pred)
    return out


if __name__ == "__main__":
    out = assemble(Path(sys.argv[1]))
    print(list(out))
    np.savez_compressed("study.npz", **out)
