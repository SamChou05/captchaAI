import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .engine import DomainError, Engine
else:
    from engine import DomainError, Engine


MANIFEST = {
    "id": "test-reel", "title": "Test reel", "brief": "Pick and order two shots",
    "max_duration_ms": 3000,
    "clips": [{"id": key, "title": key.title(), "src": f"/media/{key}.mp4", "duration_ms": 4000}
              for key in ("one", "two")],
}


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "relay.sqlite"
        self.engine = Engine(self.path, MANIFEST)
        self.run = self.engine.create_run("First run")

    def test_concurrent_claims_and_retry_are_atomic(self):
        people = ["worker:" + str(i) for i in range(14)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            assignments = list(pool.map(lambda person: self.engine.claim("a", person), people))
        leased = [(person, assignment) for person, assignment in zip(people, assignments) if assignment]
        self.assertEqual(len(leased), 4)
        self.assertEqual(len({a["task_id"] for _, a in leased}), 4)
        person, job = leased[0]
        self.assertEqual(self.engine.claim("a", person), job)
        edit = {"in_ms": 0, "out_ms": 1000}
        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(lambda _: self.engine.submit(job["token"], person, edit, []), range(8)))
        self.assertTrue(all(r == receipts[0] for r in receipts))
        with self.assertRaises(DomainError) as raised:
            self.engine.submit(job["token"], person, {"in_ms": 100, "out_ms": 1000}, [])
        self.assertEqual(raised.exception.status, 409)
        self.assertEqual(self.engine.overview()["totals"]["submissions"], 1)
        self.assertEqual(self.engine.overview()["totals"]["claims"], 4)

    def test_expiry_skip_and_fairness(self):
        self.engine.create_run("Second run")
        with patch("engine.time.time" if not __package__ else f"{__package__}.engine.time.time") as clock:
            clock.return_value = 1_000_000
            first = self.engine.claim("a", "visitor-one")
            second = self.engine.claim("b", "visitor-two")
            self.assertNotEqual(first["run_id"], second["run_id"])
            with self.assertRaises(DomainError) as wrong_person:
                self.engine.skip(first["token"], "visitor-two")
            self.assertEqual(wrong_person.exception.status, 404)
            skip = self.engine.skip(second["token"], "visitor-two")
            self.assertEqual(skip, self.engine.skip(second["token"], "visitor-two"))
            clock.return_value += 181
            self.assertEqual(self.engine.export(first["run_id"])["attempts"][0]["status"], "expired")
            with self.assertRaises(DomainError) as expired:
                self.engine.submit(first["token"], "visitor-one", {"in_ms": 100, "out_ms": 1000}, [])
            self.assertEqual(expired.exception.status, 409)
            reclaimed = self.engine.claim("c", "visitor-three")
            self.assertIsNotNone(reclaimed)
            rows = self.engine.overview()["totals"]
            self.assertEqual((rows["active_leases"], rows["skips"], rows["expired"]), (1,1,1))

    def test_independence_validation_and_approved_export_after_revision(self):
        issued = []
        submitted = []
        visitors = []
        trim_authors = {}
        revisions = 0
        while True:
            person = f"private-worker-identity-{len(visitors)}"
            visitors.append(person)
            job = self.engine.claim("pub-east" if len(visitors) % 2 else "pub-west", person)
            if not job:
                break
            self.assertLess(len(visitors), 20)
            issued.append(job["token"])
            data = job["input"]
            events = [{"type": "open", "at_ms": 0}]
            if job["kind"] == "trim":
                clip_id = data["clip"]["id"]
                trim_authors.setdefault(clip_id, []).append(person)
                edit = {"in_ms": 100 * len(trim_authors[clip_id]), "out_ms": 1700}
                with self.assertRaises(DomainError):
                    self.engine.submit(job["token"], person, {"in_ms": 5, "out_ms": 6}, events)
                with self.assertRaises(DomainError):
                    self.engine.submit(job["token"], person, edit, [{"type":"input","at_ms":0,"value":"private"}])
                events.append({"type": "trim_out", "at_ms": 40, "target": clip_id, "value": 1700})
            elif job["kind"] == "compare":
                self.assertEqual(len(data["candidates"]), 2)
                chosen = data["candidates"][1]["id"]
                events.append({"type": "play", "at_ms": 30, "target": chosen})
                edit = {"candidate_id": chosen}
            elif job["kind"] == "sequence":
                if revisions:
                    self.assertEqual(data["feedback"], "Reverse the shot order")
                    self.assertEqual(data["previous_order"], ["one","two"])
                    edit = {"order":["two","one"]}
                else:
                    edit = {"order":["one","two"]}
            elif not revisions:
                edit = {"decision":"revise","note":"Reverse the shot order"}
                revisions += 1
            else:
                edit = {"decision":"approve","note":""}
            events.append({"type":"submit","at_ms":100})
            submitted.append(self.engine.submit(job["token"], person, edit, events))
            if job["kind"] == "trim":
                # Other jobs may be available, but never the same clip's other trim or compare.
                next_job = self.engine.claim("pub-east", person)
                if next_job:
                    self.assertFalse(next_job["kind"] in ("trim", "compare")
                                     and next_job["input"]["clip"]["id"] == data["clip"]["id"])
                    self.engine.skip(next_job["token"], person)
        self.assertTrue(submitted[-1]["run_complete"])
        reopened = Engine(self.path, dict(MANIFEST, title="New manifest title"))
        export = reopened.export(self.run["id"])
        self.assertEqual(export["manifest"]["title"], MANIFEST["title"])
        self.assertEqual(export["timeline"], [{"clip_id":key,"in_ms":200,"out_ms":1700}
                                             for key in ("two","one")])
        self.assertEqual(export["run"]["total"], 10)
        self.assertEqual(export["run"]["completed"], 10)
        self.assertEqual(len(export["tasks"]), 10)
        self.assertEqual(export["review"], {"decision":"approve","note":""})
        ids = set()
        for task in export["tasks"]:
            self.assertTrue(ids.issuperset(task["parents"]))
            self.assertEqual(task["status"], "done")
            ids.add(task["id"])
        raw = json.dumps(export)
        self.assertFalse(any(secret in raw for secret in issued + visitors))
        self.assertEqual(reopened.overview()["totals"]["completed_runs"], 1)

    def test_cannot_review_own_sequence_or_select_over_budget(self):
        for i in range(7):
            person = f"person-{i}"
            job = self.engine.claim("a", person)
            data = job["input"]
            if job["kind"] == "trim":
                edit = {"in_ms":0, "out_ms":3000}
            elif job["kind"] == "compare":
                edit = {"candidate_id":data["candidates"][0]["id"]}
            else:
                with self.assertRaises(DomainError):
                    self.engine.submit(job["token"], person, {"order":["one","two"]}, [])
                edit = {"order":["two"]}
            self.engine.submit(job["token"], person, edit, [])
        for i in range(7):
            self.assertIsNone(self.engine.claim("a", f"person-{i}"))
        self.assertEqual(self.engine.claim("a", "independent-reviewer")["kind"], "review")


if __name__ == "__main__":
    unittest.main()
