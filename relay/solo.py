"""An invited editor can complete the entire project as a single comparison run."""
from contextlib import closing, contextmanager
import hashlib
import secrets
import sqlite3
import time

if __package__:
    from .engine import Engine, decode, encode, identifier, require
else:
    from engine import Engine, decode, encode, identifier, require


class Solo:
    def __init__(self, db_path, manifest):
        self.db_path = str(db_path)
        self.manifest_json = encode(manifest)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS solo_runs (
                    id TEXT PRIMARY KEY, invite_digest BLOB UNIQUE NOT NULL, title TEXT NOT NULL,
                    manifest TEXT NOT NULL, created_at REAL NOT NULL, completed_at REAL,
                    timeline TEXT, events TEXT
                )
            """)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.db_path, isolation_level=None, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    @staticmethod
    def _summary(row):
        return {"id": row["id"], "title": row["title"],
                "status": "complete" if row["completed_at"] is not None else "active",
                "created_at": row["created_at"], "completed_at": row["completed_at"]}

    @staticmethod
    def _lookup(db, invite):
        require(isinstance(invite, str) and invite.isascii() and len(invite) == 43, "Unknown editor invitation", 404)
        digest = hashlib.sha256(invite.encode("ascii")).digest()
        row = db.execute("SELECT * FROM solo_runs WHERE invite_digest=?", (digest,)).fetchone()
        require(row is not None, "Unknown editor invitation", 404)
        return row

    def create(self, title):
        require(isinstance(title, str) and 0 < len(title.strip()) <= 160, "Use a title of 1–160 characters")
        invite, run_id, now = secrets.token_urlsafe(32), identifier(), time.time()
        digest = hashlib.sha256(invite.encode("ascii")).digest()
        with self._connection() as db:
            db.execute("INSERT INTO solo_runs (id,invite_digest,title,manifest,created_at) VALUES (?,?,?,?,?)",
                       (run_id, digest, title.strip(), self.manifest_json, now))
        return {"id": run_id, "title": title.strip(), "status": "active", "created_at": now, "invite": invite}

    def public(self, invite):
        with self._connection() as db:
            row = self._lookup(db, invite)
            return {**self._summary(row), "manifest": decode(row["manifest"]), "timeline": decode(row["timeline"]) or []}

    @staticmethod
    def _check_timeline(timeline, manifest):
        clips = {clip["id"]: clip for clip in manifest["clips"]}
        require(isinstance(timeline, list) and 0 < len(timeline) <= len(clips), "Choose at least one clip")
        selected = set()
        total_duration = 0
        for cut in timeline:
            require(isinstance(cut, dict) and set(cut) == {"clip_id", "in_ms", "out_ms"},
                    "A cut needs a clip ID and start and end times")
            clip_id = cut["clip_id"]
            require(isinstance(clip_id, str) and clip_id in clips and clip_id not in selected,
                    "Choose distinct project clips")
            selected.add(clip_id)
            # A solo editor has precisely the same trim bounds as a relay editor.
            Engine._validate_result("trim", {"clip": clips[clip_id]},
                                    {"in_ms": cut["in_ms"], "out_ms": cut["out_ms"]}, manifest["max_duration_ms"])
            total_duration += cut["out_ms"] - cut["in_ms"]
        require(total_duration <= manifest["max_duration_ms"], "Sequence exceeds maximum duration")

    @staticmethod
    def _check_events(events, manifest):
        require(isinstance(events, list) and len(events) <= 512, "Invalid editor event list")
        clips = {clip["id"]: clip for clip in manifest["clips"]}
        last_time = 0
        for event in events:
            fields = {"type", "at_ms", "target", "value", "operation"}
            require(isinstance(event, dict) and {"type", "at_ms"} <= event.keys() <= fields,
                    "Invalid editor event")
            kind, elapsed, value = event["type"], event["at_ms"], event.get("value")
            require(isinstance(kind, str) and type(elapsed) is int and last_time <= elapsed <= 86_400_000,
                    "Invalid editor event or time")
            last_time = elapsed
            target = event.get("target")
            if "target" in event:
                require(isinstance(target, str) and target in clips and kind in
                        ("play", "pause", "seek", "trim_in", "trim_out", "preview"), "Unknown media target")
            if "operation" in event:
                require(kind == "move" and event["operation"] in ("earlier", "later", "include", "exclude"),
                        "Unknown sequence operation")
            if kind in ("open", "play", "pause", "submit"):
                valid = value is None
            elif kind in ("trim_in", "trim_out"):
                valid = target in clips and type(value) is int and 0 <= value <= clips[target]["duration_ms"]
            elif kind == "seek":
                valid = type(value) is int and 0 <= value <= 86_400_000
            elif kind in ("move", "select_clip"):
                valid = isinstance(value, str) and value in clips
            elif kind == "preview":
                valid = target in clips and value in ("source", "trim", "reel")
            elif kind == "overflow":
                valid = type(value) is int and 1 <= value < 2**31
            else:
                valid = False
            require(valid, "Unsupported editor event or value")

    def submit(self, invite, timeline, events):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._lookup(db, invite)
            manifest = decode(row["manifest"])
            self._check_timeline(timeline, manifest)
            self._check_events(events, manifest)
            cuts, history = encode(timeline), encode(events)
            if row["completed_at"] is None:
                db.execute("UPDATE solo_runs SET timeline=?,events=?,completed_at=? WHERE id=?",
                           (cuts, history, time.time(), row["id"]))
            else:
                require(row["timeline"] == cuts and row["events"] == history,
                        "A different edit has already been submitted", 409)
            return {"id": row["id"], "status": "complete"}

    def list(self):
        with self._connection() as db:
            return [self._summary(row) for row in db.execute(
                "SELECT id,title,created_at,completed_at FROM solo_runs ORDER BY created_at DESC")]

    def export(self, run_id):
        with self._connection() as db:
            row = db.execute("SELECT * FROM solo_runs WHERE id=?", (run_id,)).fetchone()
            require(row is not None, "Unknown solo project", 404)
            completed = row["completed_at"] is not None
            return {"schema": "showreel-solo/1", "run": self._summary(row), "manifest": decode(row["manifest"]),
                    "timeline": decode(row["timeline"]) or [], "events": decode(row["events"]) or [],
                    "review": {"decision": "approve"} if completed else None,
                    "approval_source": "editor_submit" if completed else None}
