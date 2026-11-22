"""Download the pinned public SPLASH cases and build a compact, text-free feature packet."""

import collections
import functools
import hashlib
import json
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = "https://codeload.github.com/MSR-LIT/Splash/zip/ce6f552b426f973a313d71604fdc06eb23f98069"
TOKEN = re.compile(
    r"""'(?:''|[^'])*'|"(?:""|[^"])*"|[a-zA-Z_][a-zA-Z_0-9]*|\d+(?:\.\d+)?|>=|<=|!=|<>|\S"""
)
# Terms visible in the proposal and candidate plans, recognized literally or
# through these fixed, manually chosen aliases. This is a lossy cue extractor.
OPERATORS = {
    "count": "count|how many|number of",
    "sum": "sum|total",
    "avg": "average|avg|mean",
    "distinct": "distinct|different|unique|duplicate",
    "max": "maximum|max|highest|largest",
    "min": "minimum|min|lowest|smallest",
    "group": "group|grouped|grouping",
    "order": "order|ordered|ordering|sort|sorted|sorting",
    "desc": "descending|decreasing",
    "asc": "ascending|increasing",
    "join": "join|joined|joining|corresponding",
    "where": "where|filter|filtered|condition",
    "limit": "limit|top",
    "having": "having",
    "union": "union",
    "except": "except|excluding|exclude",
    "intersect": "intersect|intersection",
    "like": "like|contains|contain",
    "between": "between",
}
IGNORE = set(
    "select from by as value and or not in is null on collate inner outer left right cross exists case when then end else true false".split()
)


def fetch_archive(scratch):
    archive = scratch / "splash.zip"
    if not archive.is_file():
        subprocess.run(["curl", "-fsSL", "--retry", "2", SOURCE, "-o", str(archive)], check=True)
    return zipfile.ZipFile(archive)


def databases(scratch):
    src = json.loads((ROOT / "db_sources.json").read_text())
    for f in src["members"]:
        name = f["db_id"]
        path = scratch / (name + ".sqlite")
        if not path.is_file():
            start = f["offset"]
            length = f["bytes"]
            raw = subprocess.check_output(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-filesize",
                    str(length + 401),
                    "-r",
                    f"{start}-{start + length + 400}",
                    src["url"],
                ]
            )
            assert raw[:4] == b"PK\x03\x04"
            offset = 30 + sum(struct.unpack_from("<HH", raw, 26))
            data = raw[offset : offset + length]
            if struct.unpack_from("<H", raw, 8)[0] == 8:
                data = zlib.decompress(data, -15)
            path.write_bytes(data)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == f["sha256"]
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        db.execute("PRAGMA query_only=ON")
        db.text_factory = bytes
        yield name, db


def literal(t):
    return t[0] in "'\"" or t[0].isdigit()


def canonical(sql):
    return tuple("value" if literal(w) else w.lower() for w in TOKEN.findall(sql) if w != ";")


def render(sql, proposal):
    # The beam has anonymized literals. Reuse visible proposal constants in
    # order only if their counts match. A new LIMIT defaults to 1.
    proposed = TOKEN.findall(proposal)
    limits = []
    values = []
    for i, t in enumerate(proposed):
        if literal(t):
            (limits if proposed[i - 1].lower() == "limit" else values).append(t)
    work = TOKEN.findall(sql)
    binds = []
    for i, t in enumerate(work):
        if t.lower() != "value":
            continue
        if work[i - 1].lower() == "limit":
            work[i] = limits.pop(0) if limits else "1"
        else:
            binds.append(i)
    if binds and len(binds) != len(values):
        return None
    for i, t in zip(binds, values):
        work[i] = t
    return " ".join(work)


@functools.lru_cache(maxsize=256)
def execute(db, sql):
    if not sql or not re.match(r"^\s*select\b", sql, re.I):
        return None
    steps = 0

    def stop():
        nonlocal steps
        steps += 1
        return steps > 200

    db.set_progress_handler(stop, 10000)
    try:
        cur = db.execute(sql)
        rows = cur.fetchmany(10001)
        return (len(cur.description), rows) if len(rows) <= 10000 else None
    except (sqlite3.Error, UnicodeError):
        return None


def same(a, b, ordered):
    if not a or not b or a[0] != b[0]:
        return False
    if ordered:
        return a[1] == b[1]
    return collections.Counter(a[1]) == collections.Counter(b[1])


def singular(w):
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


@functools.lru_cache(maxsize=10000)
def words(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return " ".join(singular(w) for w in re.findall("[a-z0-9]+", s.lower()))


@functools.lru_cache(maxsize=10000)
def variants(cue):
    if cue in OPERATORS:
        return [words(s) for s in OPERATORS[cue].split("|")]
    return [words(cue)]


def terms(seq):
    return {
        w
        for w in seq
        if re.fullmatch(r"[a-z_][a-z_0-9]*", w) and w not in IGNORE and not re.fullmatch(r"t\d+", w)
    }


def mentions(cues, text):
    s = " " + words(text) + " "
    matches = []
    for i, tok in enumerate(cues[1:], 1):
        positions = [(s.find(" " + v + " "), -len(v)) for v in variants(tok) if " " + v + " " in s]
        if positions:
            matches.append((*min(positions), i))
    return [i for _, _, i in sorted(matches)]


def process(groups, dbs, split):
    for group in groups.values():
        row = group[0][1]
        db = row["db_id"]
        desired = canonical(row["gold_parse"])
        old = canonical(row["predicted_parse"])
        beam = row["beam"]
        if canonical(beam[0][0]) != old:
            assert split == "train"
            continue
        candidates = [canonical(sql) for sql, _ in beam]
        # Gold determines training reward or held-out scoring only.
        candidates_terms = [terms(seq) for seq in candidates]
        allterms = set.union(*candidates_terms)
        # Exclude tokens identical across the 20 choices. Hitting one of these
        # cannot change a ranking derived from membership alone.
        cues = ["__other__"] + sorted(allterms - set.intersection(*candidates_terms))
        expected = terms(desired)
        topics = mentions(cues, row["question"])
        labels = []
        novel = []
        for _, r in group:
            matched = mentions(cues, r["feedback"])
            labels.append(matched[0] if matched else 0)
            # Exploratory alternate compression: foreground a mentioned
            # term that was missing from the proposal, using no reference label.
            new = next((i for i in matched if cues[i] not in candidates_terms[0]), labels[-1])
            novel.append(new)
        structural = [int(x == desired) for x in candidates]
        changes = [int(x in expected) for x in cues]
        available = [int(x in topics) for x in range(len(cues))]
        policy = dict(
            has=[list(int(x in ts) for x in cues) for ts in candidates_terms],
            operator=[int(x in OPERATORS) for x in cues],
            question=available,
            score=[round(x, 5) for _, x in beam],
            size=[len(x) for x in candidates],
        )
        output = dict(
            db=db,
            source_indices=[idx for idx, _ in group],
            responses=labels,
            novel=novel,
            policy=policy,
            simulator_gold=changes,
            expected=structural,
        )
        if split == "test":
            orig = row["predicted_parse_with_values"]
            oracle = execute(dbs[db], row["gold_parse"])
            ordering = bool(re.search(r"\border\s+by\b", row["gold_parse"], re.I))
            matches = []
            valid = []
            for sql, _ in beam:
                got = execute(dbs[db], render(sql, orig))
                valid.append(int(got is not None))
                matches.append(int(same(got, oracle, ordering)))
            output.update(
                gold_runs=oracle is not None,
                nonempty=bool(oracle and len(oracle[1])),
                execute=matches,
                valid=valid,
                literal_free=not any(literal(t) for t in TOKEN.findall(row["gold_parse"])),
            )
        if split == "test" or any(structural):
            yield output


def prepare(scratch):
    import gzip

    dbs = dict(databases(scratch))
    with fetch_archive(scratch) as z:
        sets = {}
        for split in ["train", "test"]:
            raw = json.loads(
                z.read(next(n for n in z.namelist() if n.endswith("/" + split + ".json")))
            )
            sets[split] = {r["db_id"] for r in raw}
            groups = collections.defaultdict(list)
            for i, r in enumerate(raw):
                key = tuple(r[k] for k in ["db_id", "question", "predicted_parse", "gold_parse"])
                groups[key].append((i, r))
            results = list(process(groups, dbs, split))
            text = "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in results)
            (ROOT / f"{split}.jsonl.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
            print(
                split,
                len(raw),
                "feedback rows",
                len(groups),
                "contexts",
                len(results),
                "retained",
                flush=True,
            )
    assert not sets["train"] & sets["test"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tmp))
