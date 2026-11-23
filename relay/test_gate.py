from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .engine import DomainError, Engine
    from .gate_media import gate_frame
else:
    from engine import DomainError, Engine
    from gate_media import gate_frame


HERE = Path(__file__).resolve().parent


class GateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "relay.sqlite"
        self.manifest = json.loads((HERE / "manifest.json").read_text())
        self.manifest["clips"] = self.manifest["clips"][:1]
        self.engine = Engine(self.path, self.manifest)
        self.run = self.engine.create_run("Publisher simulation")["id"]

    def claim(self, visitor):
        return self.engine.claim("arcade", visitor, "gate")

    def pick(self, visitor, job, index):
        option = job["input"]["gate"]["options"][index]
        events = [{"type": "open", "at_ms": 0}, {"type": "choose", "at_ms": 850, "value": option["id"]},
                  {"type": "submit", "at_ms": 850}]
        receipt = self.engine.submit(job["token"], visitor, option["result"], events)
        self.assertEqual(receipt, self.engine.submit(job["token"], visitor, option["result"], events))

    def test_frozen_choices_retry_and_mixed_presentation_handoffs(self):
        first = self.claim("alice")
        frozen = first["input"]["gate"]
        self.assertEqual(first["presentation"], "gate")
        self.assertEqual([o["label"] for o in frozen["options"]], ["Beginning", "Middle", "End"])
        self.assertEqual(len({o["frame_ms"] for o in frozen["options"]}), 3)
        for option in frozen["options"]:
            self.assertLessEqual(option["in_ms"], option["frame_ms"])
            self.assertLess(option["frame_ms"], option["out_ms"])
            self.assertEqual(option["out_ms"] - option["in_ms"], 1200)
        with patch.object(Engine, "_gate_choices", side_effect=AssertionError("Regenerated a live offer")):
            self.assertEqual(first, self.claim("alice"))
        self.assertIsNone(self.engine.claim("another-site", "alice"))
        with self.assertRaises(DomainError):
            self.engine.submit(first["token"], "alice", {"in_ms": 5, "out_ms": 905}, [])
        wrong = [{"type": "choose", "value": frozen["options"][2]["id"], "at_ms": 1}]
        with self.assertRaises(DomainError):
            self.engine.submit(first["token"], "alice", frozen["options"][0]["result"], wrong)
        self.pick("alice", first, 0)
        self.assertIsNone(self.engine.claim("another-site", "alice"))
        second = self.claim("bob")
        self.pick("bob", second, 2)
        self.assertIsNone(self.claim("alice"))
        comparison = self.claim("carol")
        self.assertEqual(comparison["kind"], "compare")
        self.assertEqual([o["id"] for o in comparison["input"]["gate"]["options"]],
                         [first["task_id"], second["task_id"]])
        self.pick("carol", comparison, 1)
        self.assertIsNone(self.claim("dan"))
        sequence = self.engine.claim("studio", "dan")
        self.assertEqual(sequence["kind"], "sequence")
        self.assertIsNone(self.claim("dan"))
        self.engine.submit(sequence["token"], "dan", {"order": [sequence["input"]["clips"][0]["id"]]}, [])
        self.assertIsNone(self.claim("erin"))
        review = self.engine.claim("studio", "erin")
        self.engine.submit(review["token"], "erin", {"decision": "approve", "note": ""}, [])
        export = self.engine.export(self.run)
        self.assertEqual(export["run"]["status"], "complete")
        self.assertEqual(export["attempts"][0]["gate"], frozen)
        self.assertEqual([a["selected_option_id"] for a in export["attempts"]],
                         ["beginning", "end", second["task_id"], None, None])
        self.assertEqual(export["attempts"][3]["presentation"], "studio")
        self.assertEqual(export["timeline"][0]["in_ms"], frozen["options"][2]["in_ms"])

    def test_expired_and_skipped_choices_remain_in_trace(self):
        with patch(Engine.__module__ + ".time.time", return_value=1000) as clock:
            original = self.claim("alice")
            clock.return_value += 200
            with self.assertRaises(DomainError) as error:
                self.pick("alice", original, 0)
            self.assertEqual(error.exception.status, 409)
            next_job = self.claim("bob")
            self.assertEqual(original["task_id"], next_job["task_id"])
            self.engine.skip(next_job["token"], "bob")
            self.assertNotEqual(self.claim("bob")["task_id"], next_job["task_id"])
        old, skipped, _ = self.engine.export(self.run)["attempts"]
        self.assertEqual((old["status"], skipped["status"]), ("expired", "skipped"))
        self.assertEqual(old["gate"], skipped["gate"])
        self.assertIsNone(old["selected_option_id"])

    def test_identical_cuts_reserved_for_studio(self):
        for person in ("alice", "bob"):
            job = self.claim(person)
            self.pick(person, job, 0)
        self.assertIsNone(self.claim("carol"))
        self.assertEqual(self.engine.claim("studio", "carol")["kind"], "compare")

    def test_issued_frames_are_distinct_and_cache_concurrently(self):
        job = self.claim("alice")
        clip = job["input"]["clip"]
        options = job["input"]["gate"]["options"]
        with self.assertRaises(DomainError) as error:
            self.engine.gate_frame_source(clip["sha256"], 3)
        self.assertEqual(error.exception.status, 404)

        def render(option):
            frame_ms = option["frame_ms"]
            self.assertEqual(option["thumbnail"], f"/gate-frame/{clip['sha256']}/{frame_ms}.jpg")
            source = self.engine.gate_frame_source(clip["sha256"], frame_ms)
            return gate_frame(source, frame_ms, HERE / "static/media", self.directory.name)

        with ThreadPoolExecutor(max_workers=4) as pool:
            frames = list(pool.map(render, [options[0], *options]))
        self.assertEqual(frames[0], frames[1])
        contents = {f.read_bytes() for f in frames}
        self.assertEqual(len(contents), 3)
        self.assertTrue(all(data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9") for data in contents))

    def test_legacy_studio_lease_migrates_and_submits(self):
        studio = self.engine.claim("arcade", "alice")
        fields = "id,token,task_id,publisher,visitor_key,status,claimed_at,expires_at,ended_at,result,events,receipt"
        with sqlite3.connect(self.path) as db:
            db.execute("""CREATE TABLE old_attempts (
                id TEXT PRIMARY KEY, token TEXT UNIQUE NOT NULL, task_id TEXT NOT NULL REFERENCES tasks(id),
                publisher TEXT NOT NULL, visitor_key TEXT NOT NULL, status TEXT NOT NULL,
                claimed_at REAL NOT NULL, expires_at REAL NOT NULL, ended_at REAL, result TEXT, events TEXT, receipt TEXT
            )""")
            db.execute(f"INSERT INTO old_attempts SELECT {fields} FROM attempts")
            db.execute("DROP TABLE attempts")
            db.execute("ALTER TABLE old_attempts RENAME TO attempts")
        recovered = Engine(self.path, self.manifest)
        self.assertIsNone(recovered.claim("arcade", "alice", "gate"))
        self.assertEqual(studio, recovered.claim("arcade", "alice"))
        recovered.submit(studio["token"], "alice", {"in_ms": 17, "out_ms": 1201}, [])
        attempt = recovered.export(self.run)["attempts"][0]
        self.assertEqual(attempt["presentation"], "studio")
        self.assertIsNone(attempt["gate"])
        self.assertIsNone(attempt["selected_option_id"])


if __name__ == "__main__":
    unittest.main()
