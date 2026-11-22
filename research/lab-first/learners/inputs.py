"""Join the four-option materials to the two response cohorts by headword."""

import hashlib
import json
import os
import random
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import openpyxl
from scipy.special import logit

HERE = Path(__file__).resolve().parent
ROOT = Path(
    os.environ.get("LEARNERS_CACHE", "/private/tmp/lab-first/learners")
).resolve()
V4 = "student vocabulary test study 4.xlsx"
M4 = "New stimuli vocabulary test based on divergences in AoA-3.xlsx"
V5 = "student_vocabulary_test_study5.xlsx"
M5 = "stuvoc2.xlsx"
R4 = "student_vocabulary_test_study_4.R"
source = ROOT / "source"


def fetch():
    spec = json.loads((HERE / "sources.json").read_text())
    source.mkdir(parents=True, exist_ok=True)
    for name, record in spec.items():
        path = source / name
        if (
            path.exists()
            and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        ):
            continue
        with urlopen(record["url"], timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Source hash mismatch for {name}")
        path.write_bytes(data)


def table(name):
    book = openpyxl.load_workbook(source / name, read_only=True, data_only=True)
    try:
        return list(book.worksheets[0].values)
    finally:
        book.close()


def normalize(s):
    return " ".join(str(s).replace("<", "").replace(">", "").lower().split()).strip(
        " ."
    )


def cohort(name, start, n):
    rows = table(name)
    labels = [normalize(s) for s in rows[0][start : start + n]]
    y = np.array([r[start : start + n] for r in rows[1:]], float)
    assert set(y.ravel()) == {0.0, 1.0}
    return labels, y


def load():
    fetch()
    w, y = cohort(V4, 7, 200)
    chosen, y5 = cohort(V5, 397, 50)
    assert y.shape == (189, 200) and y5.shape == (182, 50)
    m = {normalize(row[0]): row for row in table(M4)[1:] if row[0]}
    assert len(m) == len(w) and set(m) == set(w)
    ready = {normalize(row[0]): row for row in table(M5)[1:51]}
    assert set(ready) == set(chosen)
    for word, row in ready.items():
        assert list(map(normalize, row[1:6])) == list(map(normalize, m[word][6:11]))
    script = (source / R4).read_text()
    order = re.search(
        r"VocTest3= subset\(voc, select = c\((.*?)\)", script, re.DOTALL
    ).group(1)
    assert {v.strip() for v in order.split(",")} == set(chosen)
    roster = np.array([w.index(k) for k in chosen])
    with np.load(HERE / "predictions.npz") as z:
        assert w == z["word"].tolist()
        names = ["codex", "gemma", "qwen"]
        raw = {k: z[k] for k in names}
        freq = z["frequencies"]
    norms = []
    for word in w:
        fields = m[word]
        v = [
            fields[i] if isinstance(fields[i], (float, int)) else np.nan
            for i in [1, 3, 4, 5]
        ]
        norms.append([len(word), *v])
    norm = np.array(norms)
    norm = np.column_stack([norm, logit(norm[:, 1].clip(0.01, 0.99)), freq])
    spec = {"specialist": norm}
    # Low/high forecast difference predicts item discrimination. Confidence in
    # the key contributes an independent zero-shot problem-solving feature.
    models = {}
    for k, v in raw.items():
        lo, hi, ave, hit, confidence = v.T
        feat = np.column_stack([lo, hi, ave, ave**2, hi - lo, hit, confidence])
        models[k] = feat
        spec[k] = np.column_stack([norm, feat])
    spec["combined"] = np.column_stack([norm, *models.values()])
    # Reconstruct the authors' pooled item table as a source and scoring audit.
    pooled = np.vstack([y[:, roster], y5])
    r = [np.corrcoef(col, pooled.sum(axis=1) - col)[0, 1] for col in pooled.T]
    expected = np.array([ready[word][6:8] for word in chosen])
    assert np.allclose(
        np.column_stack([pooled.mean(0), r]), expected, atol=1e-7, rtol=0
    )
    return {"y": y, "y5": y5, "roster": roster, "x": spec, "teachers": raw, "words": w}


def cases():
    """The same option permutations and order seen by all three observers."""
    rng = random.Random(38122)
    result = []
    for row in table(M4)[1:]:
        if row[0]:
            word = normalize(row[0])
            key = row[7].strip()
            opts = [v.strip() for v in row[7:11]]
            rng.shuffle(opts)
            result.append(
                {
                    "word": word,
                    "context": row[6].strip(),
                    "options": opts,
                    "key": opts.index(key),
                }
            )
    rng.shuffle(result)
    assert len(result) == 200
    return result


def freeze():
    from wordfreq import zipf_frequency

    fetch()
    rows = cases()
    w, _ = cohort(V4, 7, 200)
    by_word = {row["word"]: row for row in rows}
    out = {"word": w}
    # Reuse the fixed independent Codex estimates. They are numeric observations.
    with np.load(HERE / "predictions.npz") as frozen:
        assert w == frozen["word"].tolist()
        out["codex"] = frozen["codex"]
    for k in ("qwen", "gemma"):
        v = {}
        rec = [
            json.loads(line)
            for line in (ROOT / (k + ".jsonl")).read_text().splitlines()
        ]
        assert [r["word"] for r in rec] == [x["word"] for x in rows]
        for r, row in zip(rec, rows):
            p = np.array(r["solve"])
            key = row["key"]
            v[r["word"]] = [
                np.dot(r[dim], np.linspace(0.05, 0.95, 10))
                for dim in ("low", "high", "average")
            ] + [p.argmax() == key, logit(np.clip(p[key], 1e-6, 1 - 1e-6))]
        out[k] = [v[key] for key in w]

    def freq(k):
        return zipf_frequency(k, "en")

    def option(t):
        return np.mean([freq(s) for s in re.findall("[a-z]+", t.lower())])

    f = []
    for key in w:
        row = by_word[key]
        opt = np.array([option(s) for s in row["options"]])
        f.append([freq(key), opt[row["key"]], opt.mean(), opt.std()])
    out["frequencies"] = f
    np.savez_compressed(ROOT / "rebuilt.npz", **out)


if __name__ == "__main__":
    freeze()
