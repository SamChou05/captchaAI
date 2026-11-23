"""Transactional assignment, editing and provenance for the showreel relay."""
from contextlib import contextmanager, closing
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time


class DomainError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def require(condition, message, status=400):
    if not condition:
        raise DomainError(message, status)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def decode(value):
    return None if value is None else json.loads(value)


def identifier():
    return secrets.token_hex(12)


SCHEMA = """
CREATE TABLE IF NOT EXISTS installation (id INTEGER PRIMARY KEY, secret BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, manifest TEXT NOT NULL,
    created_at REAL NOT NULL, completed_at REAL, total INTEGER NOT NULL,
    completed INTEGER NOT NULL DEFAULT 0, final_edit TEXT
);
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id), kind TEXT NOT NULL,
    clip_id TEXT, parents TEXT NOT NULL, input TEXT NOT NULL, result TEXT,
    created_at REAL NOT NULL, completed_at REAL
);
CREATE TABLE IF NOT EXISTS dispatch (
    run_id TEXT PRIMARY KEY REFERENCES runs(id), last_claimed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, token TEXT UNIQUE NOT NULL, task_id TEXT NOT NULL REFERENCES tasks(id),
    publisher TEXT NOT NULL, visitor_key TEXT NOT NULL, status TEXT NOT NULL,
    claimed_at REAL NOT NULL, expires_at REAL NOT NULL, ended_at REAL,
    result TEXT, events TEXT, receipt TEXT,
    presentation TEXT NOT NULL DEFAULT 'studio', gate TEXT, selected_option_id TEXT
);
CREATE TABLE IF NOT EXISTS gate_frames (
    digest TEXT NOT NULL, frame_ms INTEGER NOT NULL, clip TEXT NOT NULL,
    PRIMARY KEY (digest, frame_ms)
);
CREATE INDEX IF NOT EXISTS task_run_kind ON tasks(run_id, kind, clip_id);
CREATE INDEX IF NOT EXISTS ready_tasks ON tasks(created_at) WHERE result IS NULL;
CREATE INDEX IF NOT EXISTS attempt_task ON attempts(task_id);
CREATE INDEX IF NOT EXISTS attempt_visitor ON attempts(visitor_key,status,task_id);
CREATE INDEX IF NOT EXISTS expiring_attempts ON attempts(expires_at) WHERE status='leased';
CREATE UNIQUE INDEX IF NOT EXISTS one_lease_per_task ON attempts(task_id) WHERE status='leased';
CREATE UNIQUE INDEX IF NOT EXISTS one_lease_per_visitor ON attempts(visitor_key) WHERE status='leased';
"""


class Engine:
    def __init__(self, db_path, manifest, lease_seconds=180):
        require(isinstance(lease_seconds, (int, float)) and lease_seconds > 0, "Invalid lease duration")
        require(isinstance(manifest, dict) and all(manifest.get(k) for k in ("id", "title", "brief")),
                "Missing project identity or brief")
        require(type(manifest.get("max_duration_ms")) is int and manifest["max_duration_ms"] > 0,
                "Invalid project duration")
        clips = manifest.get("clips")
        require(isinstance(clips, list) and clips, "A project needs at least one clip")
        for clip in clips:
            require(isinstance(clip, dict) and all(isinstance(clip.get(k), str) and clip[k]
                    for k in ("id", "title", "src")) and type(clip.get("duration_ms")) is int
                    and clip["duration_ms"] > 0, "Invalid clip")
        require(len({clip["id"] for clip in clips}) == len(clips), "Duplicate clip IDs")
        self.manifest = decode(encode(manifest))
        self.db_path = str(db_path)
        self.lease_seconds = lease_seconds
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        with self._transaction() as db:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(attempts)")}
            for column, declaration in (("presentation", "TEXT NOT NULL DEFAULT 'studio'"),
                                        ("gate", "TEXT"), ("selected_option_id", "TEXT")):
                if column not in columns:
                    db.execute(f"ALTER TABLE attempts ADD COLUMN {column} {declaration}")
            db.execute("INSERT OR IGNORE INTO installation VALUES (1, ?)", (secrets.token_bytes(32),))
            self._secret = db.execute("SELECT secret FROM installation WHERE id=1").fetchone()[0]

    def _connect(self):
        db = sqlite3.connect(self.db_path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def _transaction(self, write=True):
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _visitor(self, participant):
        require(isinstance(participant, str) and 0 < len(participant) <= 256, "Invalid participant")
        return hmac.new(self._secret, participant.encode(), hashlib.sha256).hexdigest()

    @staticmethod
    def _add_task(db, run_id, kind, parents, task_input, now, clip_id=None):
        task_id = identifier()
        db.execute("INSERT INTO tasks (id,run_id,kind,clip_id,parents,input,created_at) VALUES (?,?,?,?,?,?,?)",
                   (task_id, run_id, kind, clip_id, encode(parents), encode(task_input), now))
        return task_id

    @staticmethod
    def _run(row):
        return {"id": row["id"], "title": row["title"], "created_at": row["created_at"],
                "completed_at": row["completed_at"], "status": "complete" if row["completed_at"] else "active",
                "completed": row["completed"], "total": row["total"]}

    def create_run(self, title):
        require(isinstance(title, str) and 0 < len(title.strip()) <= 160, "Use a title of 1–160 characters")
        now, run_id = time.time(), identifier()
        manifest = self.manifest
        with self._transaction() as db:
            db.execute("INSERT INTO runs (id,title,manifest,created_at,total) VALUES (?,?,?,?,?)",
                       (run_id, title.strip(), encode(manifest), now, 3 * len(manifest["clips"]) + 2))
            for clip in manifest["clips"]:
                for _ in range(2):
                    self._add_task(db, run_id, "trim", [], {"clip": clip}, now, clip["id"])
            return self._run(db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())

    @staticmethod
    def _expire(db, now):
        db.execute("UPDATE attempts SET status='expired',ended_at=expires_at WHERE status='leased' "
                   "AND expires_at<=?", (now,))

    @staticmethod
    def _assignment(db, token):
        row = db.execute("""
            SELECT a.token, a.expires_at, a.presentation, a.gate, t.id AS task_id, t.kind, t.input,
                   r.id AS run_id, r.title AS run_title, r.manifest
            FROM attempts a JOIN tasks t ON t.id=a.task_id JOIN runs r ON r.id=t.run_id
            WHERE a.token=?
        """, (token,)).fetchone()
        manifest = decode(row["manifest"])
        assignment = {key: row[key] for key in
                      ("token","expires_at","task_id","kind","run_id","run_title","presentation")}
        assignment.update(brief=manifest["brief"], max_duration_ms=manifest["max_duration_ms"],
                          input={**decode(row["input"]), "max_duration_ms": manifest["max_duration_ms"]})
        if row["gate"] is not None:
            assignment["input"]["gate"] = decode(row["gate"])
        return assignment

    @staticmethod
    def _gate_choices(kind, task_input, budget):
        clip = task_input["clip"]
        digest = clip.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            return None
        if not re.fullmatch(r"/media/[a-z0-9_-]+-" + digest[:16] + r"\.mp4", clip["src"]):
            return None
        options = []

        def add_option(key, label, start, end, result):
            frame = (start + end) // 2
            options.append({"id": key, "label": label, "in_ms": start, "out_ms": end,
                            "frame_ms": frame, "thumbnail": f"/gate-frame/{digest}/{frame}.jpg",
                            "result": result})

        if kind == "trim":
            duration = clip["duration_ms"]
            span = min(1200, duration // 3, budget)
            if span < 200:
                return None
            prompt = "Pick the best moment"
            for label, start in zip(("Beginning", "Middle", "End"), (0, (duration - span) // 2, duration - span)):
                end = start + span
                add_option(label.lower(), label, start, end, {"in_ms": start, "out_ms": end})
        else:
            prompt = "Which cut would you keep?"
            for label, cut in zip(("Cut A", "Cut B"), task_input["candidates"]):
                add_option(cut["id"], label, cut["in_ms"], cut["out_ms"], {"candidate_id": cut["id"]})
            # Nearly identical representative frames cannot support a meaningful still-image comparison.
            if len(options) != 2 or abs(options[0]["frame_ms"] - options[1]["frame_ms"]) < 200:
                return None
        return {"version": 1, "prompt": prompt, "options": options}

    def gate_frame_source(self, digest, milliseconds):
        with self._transaction(write=False) as db:
            row = db.execute("SELECT clip FROM gate_frames WHERE digest=? AND frame_ms=?",
                             (digest, milliseconds)).fetchone()
            require(row is not None, "Unknown gate frame", 404)
            return decode(row["clip"])

    def claim(self, publisher, participant, presentation="studio"):
        require(isinstance(publisher, str) and 0 < len(publisher) <= 128, "Invalid publisher")
        require(presentation in ("studio", "gate"), "Unknown presentation")
        visitor = self._visitor(participant)
        with self._transaction() as db:
            now = time.time()
            self._expire(db, now)
            active = db.execute("SELECT token,publisher,presentation FROM attempts "
                                "WHERE visitor_key=? AND status='leased'", (visitor,)).fetchone()
            if active:
                if active["presentation"] != presentation:
                    return None
                require(active["publisher"] == publisher, "Finish your existing assignment first", 409)
                return self._assignment(db, active["token"])
            ready = db.execute("""
                SELECT t.id,t.run_id,t.kind,t.input,json_extract(r.manifest,'$.max_duration_ms') AS budget
                FROM tasks t JOIN runs r ON r.id=t.run_id LEFT JOIN dispatch d ON d.run_id=t.run_id
                WHERE t.result IS NULL
                  AND (:presentation='studio' OR t.kind IN ('trim','compare'))
                  AND NOT EXISTS (SELECT 1 FROM attempts a WHERE a.task_id=t.id AND a.status='leased')
                  AND NOT EXISTS (SELECT 1 FROM attempts a WHERE a.task_id=t.id
                                  AND a.visitor_key=:visitor AND a.status='skipped')
                  AND NOT EXISTS (
                     SELECT 1 FROM attempts a JOIN tasks prior ON prior.id=a.task_id
                     WHERE a.visitor_key=:visitor AND a.status='submitted' AND prior.run_id=t.run_id
                       AND (t.kind='review' OR (t.kind IN ('trim','compare')
                            AND prior.kind='trim' AND prior.clip_id=t.clip_id))
                  )
                ORDER BY COALESCE(d.last_claimed_at,0),
                         CASE t.kind WHEN 'review' THEN 0 WHEN 'sequence' THEN 1
                                     WHEN 'compare' THEN 2 ELSE 3 END, t.created_at, t.rowid
                LIMIT :limit
            """, {"visitor": visitor, "presentation": presentation, "limit": 1 if presentation == "studio" else -1})
            gate = None
            for task in ready:
                if presentation == "studio":
                    break
                task_input = decode(task["input"])
                gate = self._gate_choices(task["kind"], task_input, task["budget"])
                if gate:
                    clip = task_input["clip"]
                    db.executemany("INSERT OR IGNORE INTO gate_frames VALUES (?,?,?)",
                                   [(clip["sha256"], o["frame_ms"], encode(clip)) for o in gate["options"]])
                    break
            else:
                return None
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO dispatch VALUES (?,?) ON CONFLICT(run_id) DO UPDATE "
                       "SET last_claimed_at=excluded.last_claimed_at", (task["run_id"], now))
            db.execute("INSERT INTO attempts (id,token,task_id,publisher,visitor_key,status,claimed_at,"
                       "expires_at,presentation,gate) VALUES (?,?,?,?,?,'leased',?,?,?,?)",
                       (identifier(), token, task["id"], publisher, visitor, now, now + self.lease_seconds,
                        presentation, encode(gate) if gate else None))
            return self._assignment(db, token)

    @staticmethod
    def _load_attempt(db, token, visitor):
        require(isinstance(token, str) and len(token) <= 128, "Unknown assignment", 404)
        attempt = db.execute("SELECT * FROM attempts WHERE token=? AND visitor_key=?",
                             (token, visitor)).fetchone()
        require(attempt is not None, "Unknown assignment", 404)
        return attempt

    @staticmethod
    def _active(attempt, now):
        require(attempt["status"] == "leased" and attempt["expires_at"] > now,
                "Assignment is no longer available", 409)

    def skip(self, token, participant):
        visitor = self._visitor(participant)
        with self._transaction() as db:
            now = time.time()
            attempt = self._load_attempt(db, token, visitor)
            if attempt["status"] == "skipped":
                return decode(attempt["receipt"])
            self._active(attempt, now)
            receipt = {"status": "skipped", "task_id": attempt["task_id"]}
            db.execute("UPDATE attempts SET status='skipped',ended_at=?,receipt=? WHERE id=?",
                       (now, encode(receipt), attempt["id"]))
            return receipt

    @staticmethod
    def _validate_result(kind, task_input, result, budget):
        require(isinstance(result, dict), "Expected an edit object")
        if kind == "trim":
            require(set(result) == {"in_ms", "out_ms"}, "Trim needs start and end times")
            start, end = result["in_ms"], result["out_ms"]
            minimum = min(200, task_input["clip"]["duration_ms"], budget)
            require(type(start) is int and type(end) is int and
                    0 <= start < end <= task_input["clip"]["duration_ms"] and minimum <= end - start <= budget,
                    "Trim falls outside the clip or project duration")
        elif kind == "compare":
            require(set(result) == {"candidate_id"} and isinstance(result["candidate_id"], str)
                    and result["candidate_id"] in
                    [c["id"] for c in task_input["candidates"]], "Choose an existing candidate")
        elif kind == "sequence":
            order = result.get("order")
            spans = {c["id"]: c["out_ms"] - c["in_ms"] for c in task_input["clips"]}
            require(set(result) == {"order"} and isinstance(order, list) and 0 < len(order) <= len(spans)
                    and all(isinstance(item, str) and item in spans for item in order)
                    and len(set(order)) == len(order), "Choose a nonempty sequence of distinct clips")
            require(sum(spans[item] for item in order) <= budget, "Sequence exceeds maximum duration")
        else:
            require(set(result) == {"decision", "note"} and isinstance(result["decision"], str)
                    and result["decision"] in ("approve", "revise")
                    and isinstance(result["note"], str) and len(result["note"]) <= 1000,
                    "Review needs a decision and a note of up to 1,000 characters")
            require(result["decision"] != "revise" or bool(result["note"].strip()),
                    "Describe the requested change")

    @staticmethod
    def _validate_events(events, task_input, gate=None):
        require(isinstance(events, list) and len(events) <= 128, "Invalid editor event list")
        clip_ids = {c["id"] for c in task_input.get("clips", []) + task_input.get("timeline", [])}
        if "clip" in task_input:
            clip_ids.add(task_input["clip"]["id"])
        candidate_ids = {c["id"] for c in task_input.get("candidates", [])}
        choice_ids = {o["id"] for o in gate["options"]} if gate else candidate_ids
        previous = -1
        for event in events:
            fields = {"type", "at_ms", "value", "target", "operation"}
            require(isinstance(event, dict) and {"type","at_ms"} <= event.keys() <= fields,
                    "Invalid editor event")
            kind, at = event["type"], event["at_ms"]
            require(isinstance(kind, str), "Invalid editor event type")
            if gate:
                require(kind in ("open", "choose", "submit"), "Unsupported gate event")
            require(type(at) is int and previous <= at <= 86_400_000 and at >= 0, "Invalid event time")
            previous = at
            value = event.get("value")
            if "target" in event:
                require(kind in ("play","pause","seek","trim_in","trim_out") and isinstance(event["target"], str)
                        and event["target"] in clip_ids | candidate_ids, "Unknown media event target")
            if "operation" in event:
                require(kind == "move" and event["operation"] in ("earlier","later","include","exclude"),
                        "Unknown sequence operation")
            if kind in ("open","play","pause","submit"):
                valid = value is None
            elif kind in ("seek","trim_in","trim_out"):
                valid = type(value) is int and 0 <= value <= 86_400_000
            elif kind == "overflow":
                valid = type(value) is int and 1 <= value < 2**31
            elif kind == "choose":
                valid = isinstance(value, str) and value in choice_ids
            elif kind == "move":
                valid = isinstance(value, str) and value in clip_ids
            elif kind == "review":
                valid = value in ("approve","revise")
            else:
                valid = False
            require(valid, "Unsupported editor event or value")

    def submit(self, token, participant, result, events):
        visitor = self._visitor(participant)
        with self._transaction() as db:
            now = time.time()
            attempt = self._load_attempt(db, token, visitor)
            task = db.execute("SELECT * FROM tasks WHERE id=?", (attempt["task_id"],)).fetchone()
            run = db.execute("SELECT * FROM runs WHERE id=?", (task["run_id"],)).fetchone()
            manifest, task_input = decode(run["manifest"]), decode(task["input"])
            self._validate_result(task["kind"], task_input, result, manifest["max_duration_ms"])
            gate = decode(attempt["gate"])
            self._validate_events(events, task_input, gate)
            selected = None
            if gate:
                selected = next((o["id"] for o in gate["options"] if result == o["result"]), None)
                require(selected is not None, "Choose one of the offered options")
                choices = [event["value"] for event in events if event["type"] == "choose"]
                require(not choices or choices[-1] == selected, "Choice event does not match the submitted option")
            if attempt["status"] == "submitted":
                require(attempt["result"] == encode(result) and attempt["events"] == encode(events),
                        "A different edit was already submitted", 409)
                return decode(attempt["receipt"])
            self._active(attempt, now)
            db.execute("UPDATE tasks SET result=?,completed_at=? WHERE id=?", (encode(result), now, task["id"]))
            db.execute("UPDATE runs SET completed=completed+1 WHERE id=?", (run["id"],))
            self._advance(db, task, task_input, result, manifest, now)
            receipt = {"status": "submitted", "task_id": task["id"], "run_id": run["id"],
                       "run_complete": task["kind"] == "review" and result.get("decision") == "approve"}
            db.execute("UPDATE attempts SET result=?,events=?,receipt=?,status='submitted',ended_at=?,"
                       "selected_option_id=? WHERE id=?",
                       (encode(result), encode(events), encode(receipt), now, selected, attempt["id"]))
            return receipt

    def _advance(self, db, task, task_input, result, manifest, now):
        run_id, kind = task["run_id"], task["kind"]
        if kind == "trim":
            rows = db.execute("SELECT id,result FROM tasks WHERE run_id=? AND kind='trim' AND clip_id=? "
                              "AND result IS NOT NULL ORDER BY rowid", (run_id, task["clip_id"])).fetchall()
            if len(rows) == 2:
                candidates = [dict(id=r["id"], **decode(r["result"])) for r in rows]
                self._add_task(db, run_id, "compare", [r["id"] for r in rows],
                               {"clip": task_input["clip"], "candidates": candidates}, now, task["clip_id"])
        elif kind == "compare":
            rows = db.execute("SELECT id,clip_id,input,result FROM tasks WHERE run_id=? AND kind='compare' "
                              "AND result IS NOT NULL", (run_id,)).fetchall()
            if len(rows) == len(manifest["clips"]):
                by_clip = {row["clip_id"]: row for row in rows}
                parents, clips = [], []
                for clip in manifest["clips"]:
                    row = by_clip[clip["id"]]
                    chosen = decode(row["result"])["candidate_id"]
                    trim = next(c for c in decode(row["input"])["candidates"] if c["id"] == chosen)
                    clips.append(dict(clip, in_ms=trim["in_ms"], out_ms=trim["out_ms"]))
                    parents.append(row["id"])
                self._add_task(db, run_id, "sequence", parents, {"clips": clips}, now)
        elif kind == "sequence":
            pool = {clip["id"]: clip for clip in task_input["clips"]}
            timeline = [pool[clip_id] for clip_id in result["order"]]
            self._add_task(db, run_id, "review", [task["id"]], {"timeline": timeline}, now)
        elif result["decision"] == "approve":
            timeline = [{"clip_id": c["id"], "in_ms": c["in_ms"], "out_ms": c["out_ms"]}
                        for c in task_input["timeline"]]
            db.execute("UPDATE runs SET completed_at=?,final_edit=? WHERE id=?", (now, encode(timeline), run_id))
        else:
            sequence_id = decode(task["parents"])[0]
            sequence = db.execute("SELECT input,result FROM tasks WHERE id=?", (sequence_id,)).fetchone()
            revision = {"clips": decode(sequence["input"])["clips"], "feedback": result["note"],
                        "previous_order": decode(sequence["result"])["order"]}
            self._add_task(db, run_id, "sequence", [task["id"]], revision, now)
            db.execute("UPDATE runs SET total=total+2 WHERE id=?", (run_id,))

    def overview(self):
        now = time.time()
        with self._transaction(write=False) as db:
            runs = [self._run(row) for row in db.execute("SELECT * FROM runs ORDER BY created_at DESC")]
            publishers = [dict(row) for row in db.execute("""
                SELECT publisher AS id, COUNT(*) AS claims, SUM(status='submitted') AS submissions,
                       SUM(status='skipped') AS skips,
                       SUM(status='expired' OR (status='leased' AND expires_at<=?)) AS expired,
                       SUM(status='leased' AND expires_at>?) AS active_leases
                FROM attempts GROUP BY publisher ORDER BY publisher
            """, (now, now))]
            totals = {key: sum(p[key] for p in publishers) for key in
                      ("claims","submissions","skips","expired","active_leases")}
            totals.update(runs=len(runs), completed_runs=sum(r["status"] == "complete" for r in runs))
            return {"runs": runs, "publishers": publishers, "totals": totals}

    def export(self, run_id):
        with self._transaction(write=False) as db:
            now = time.time()
            run = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            require(run is not None, "Unknown run", 404)
            tasks = []
            for row in db.execute("SELECT * FROM tasks WHERE run_id=? ORDER BY rowid", (run_id,)):
                task = {k: row[k] for k in ("id","kind","clip_id","created_at","completed_at")}
                task.update({k: decode(row[k]) for k in ("parents","input","result")})
                task["status"] = "done" if task["result"] is not None else "ready"
                tasks.append(task)
            by_id = {t["id"]: t for t in tasks}
            attempts, visitors = [], {}
            for row in db.execute("""
                    SELECT a.* FROM attempts a JOIN tasks t ON t.id=a.task_id WHERE t.run_id=? ORDER BY a.rowid
            """, (run_id,)):
                item = {k: row[k] for k in ("id","task_id","publisher","status","claimed_at","expires_at","ended_at")}
                if item["status"] == "leased":
                    if row["expires_at"] <= now:
                        item.update(status="expired", ended_at=row["expires_at"])
                    else:
                        by_id[row["task_id"]]["status"] = "leased"
                alias = visitors.setdefault(row["visitor_key"], f"visitor-{len(visitors) + 1}")
                item.update(visitor=alias, events=decode(row["events"]) or [], result=decode(row["result"]))
                item.update(presentation=row["presentation"], gate=decode(row["gate"]),
                            selected_option_id=row["selected_option_id"])
                attempts.append(item)
            reviews = [t["result"] for t in tasks if t["kind"] == "review" and t["result"]]
            return {"schema": "showreel-relay/1", "run": self._run(run), "manifest": decode(run["manifest"]),
                    "tasks": tasks, "attempts": attempts, "timeline": decode(run["final_edit"]) or [],
                    "review": reviews[-1] if reviews else None}
