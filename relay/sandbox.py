"""Repeatable local checkpoint samples. Test work never enters a live run."""
import hashlib
import secrets
import time

if __package__:
    from .engine import Engine, encode, identifier
else:
    from engine import Engine, encode, identifier


class CheckpointSandbox(Engine):
    def __init__(self, db_path, manifest, lease_seconds):
        super().__init__(db_path, manifest, lease_seconds)
        self.manifest_json = encode(self.manifest)
        self.collection = hashlib.sha256(self.manifest_json.encode()).hexdigest()[:24]
        self.examples = []
        for clip in self.manifest["clips"]:
            gate = self._gate_choices("trim", {"clip": clip}, self.manifest["max_duration_ms"])
            if gate:
                self.examples.append((clip, gate))
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS sandbox_testers (
                attempt_id TEXT PRIMARY KEY REFERENCES attempts(id), tester_key TEXT NOT NULL)""")

    def open_panel(self, publisher, participant, panel):
        # The signed panel owns its lease. Two tabs from the same tester may run
        # independently, while a retry on a single panel always finds the same sample.
        panel_key = self._visitor(panel)
        tester_key = self._visitor(participant)
        with self._transaction() as db:
            now = time.time()
            self._expire(db, now)
            existing = db.execute("SELECT token FROM attempts WHERE visitor_key=?", (panel_key,)).fetchone()
            if existing:
                return self._assignment(db, existing["token"])
            if not self.examples:
                return None
            db.execute("INSERT OR IGNORE INTO runs(id,title,manifest,created_at,total) VALUES(?,?,?,?,0)",
                       (self.collection, "Checkpoint tests", self.manifest_json, now))
            index = db.execute("SELECT total FROM runs WHERE id=?", (self.collection,)).fetchone()["total"]
            clip, gate = self.examples[index % len(self.examples)]
            task = self._add_task(db, self.collection, "trim", [], {"clip": clip}, now, clip["id"])
            token, attempt_id = secrets.token_urlsafe(32), identifier()
            db.execute("""INSERT INTO attempts(id,token,task_id,publisher,visitor_key,status,claimed_at,
                expires_at,presentation,gate) VALUES(?,?,?,?,?,'leased',?,?,'gate',?)""",
                       (attempt_id, token, task, publisher, panel_key, now, now + self.lease_seconds, encode(gate)))
            db.execute("INSERT INTO sandbox_testers VALUES(?,?)", (attempt_id, tester_key))
            db.executemany("INSERT OR IGNORE INTO gate_frames VALUES(?,?,?)",
                           [(clip["sha256"], o["frame_ms"], encode(clip)) for o in gate["options"]])
            db.execute("UPDATE runs SET total=total+1 WHERE id=?", (self.collection,))
            return self._assignment(db, token)

    def _advance(self, db, task, task_input, result, manifest, now):
        # A test sample is terminal. Repeating a choice does not create a comparison.
        pass

    def collections(self):
        with self._transaction(write=False) as db:
            return [dict(self._run(r), source="sandbox") for r in
                    db.execute("SELECT * FROM runs ORDER BY created_at DESC")]

    def export(self, run_id):
        record = super().export(run_id)
        record.update(schema="captcha-ai-checkpoint-tests/1", source="sandbox")
        record["run"]["source"] = "sandbox"
        with self._transaction(write=False) as db:
            testers = dict(db.execute("""SELECT s.attempt_id, s.tester_key FROM sandbox_testers s
                JOIN attempts a ON a.id=s.attempt_id JOIN tasks t ON t.id=a.task_id WHERE t.run_id=?""", (run_id,)))
        aliases = {}
        tasks = {t["id"]: t for t in record["tasks"]}
        for attempt in record["attempts"]:
            attempt["visitor"] = aliases.setdefault(testers[attempt["id"]], f"tester-{len(aliases) + 1}")
            if attempt["status"] in ("skipped", "expired"):
                tasks[attempt["task_id"]]["status"] = attempt["status"]
        return record
