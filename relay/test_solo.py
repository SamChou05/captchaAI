from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

if __package__:
    from .engine import DomainError, Engine
    from .solo import Solo
    from .test_engine import MANIFEST
else:
    from engine import DomainError, Engine
    from solo import Solo
    from test_engine import MANIFEST


class SoloTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.database = Path(temporary.name) / "workspace.sqlite"
        self.relay = Engine(self.database, MANIFEST)
        self.solo = Solo(self.database, MANIFEST)
        self.created = self.solo.create("One editor")
        self.invite = self.created["invite"]
        self.cuts = [{"clip_id": "two", "in_ms": 100, "out_ms": 600},
                     {"clip_id": "one", "in_ms": 400, "out_ms": 700}]
        self.events = [{"type":"open","at_ms":0},
                       {"type":"select_clip","at_ms":10,"value":"two"},
                       {"type":"preview","at_ms":12,"value":"source","target":"two"},
                       {"type":"trim_in","at_ms":100,"target":"two","value":100},
                       {"type":"move","at_ms":200,"operation":"earlier","value":"two"},
                       {"type":"submit","at_ms":300}]

    def test_same_material_and_independent_concurrent_finalization(self):
        self.relay.create_run("Relay comparison")
        self.assertEqual(self.relay.overview()["totals"]["runs"], 1)
        active = self.solo.public(self.invite)
        self.assertEqual(active["manifest"], MANIFEST)
        self.assertEqual(active["status"], "active")
        self.assertEqual(active["timeline"], [])
        with ThreadPoolExecutor(max_workers=6) as pool:
            receipts = list(pool.map(lambda _: self.solo.submit(self.invite, self.cuts, self.events), range(6)))
        self.assertEqual(receipts, [{"id": self.created["id"], "status":"complete"}] * 6)
        with self.assertRaises(DomainError) as conflict:
            self.solo.submit(self.invite, self.cuts[:1], self.events)
        self.assertEqual(conflict.exception.status, 409)
        reopened = Solo(self.database, dict(MANIFEST, max_duration_ms=5000))
        export = reopened.export(self.created["id"])
        self.assertEqual(export["manifest"], MANIFEST)
        self.assertEqual(export["timeline"], self.cuts)
        self.assertEqual(export["events"], self.events)
        self.assertEqual(export["review"], {"decision":"approve"})
        self.assertEqual(export["approval_source"], "editor_submit")
        self.assertEqual(reopened.list(), [export["run"]])
        self.assertNotIn(self.invite, json.dumps([export, reopened.list(), reopened.public(self.invite)]))
        self.assertNotIn(self.invite, self.database.read_bytes().decode("latin1"))
        with sqlite3.connect(self.database) as db:
            digest = db.execute("SELECT invite_digest FROM solo_runs").fetchone()[0]
            self.assertEqual(len(digest), 32)
        self.assertEqual(self.relay.overview()["totals"]["submissions"], 0)

    def test_reject_invalid_events_bounds_duplicates_and_invite(self):
        for bad in (
            [], [dict(self.cuts[0], clip_id="outside")], [self.cuts[0], self.cuts[0]],
            [dict(self.cuts[0], in_ms=115, out_ms=200)], [dict(self.cuts[0], out_ms=4001)],
            [dict(self.cuts[0], in_ms=0, out_ms=2900), self.cuts[1]],
        ):
            with self.subTest(timeline=bad), self.assertRaises(DomainError):
                self.solo.submit(self.invite, bad, self.events)
        for bad in (
            [{"type":"review","at_ms":0,"value":"approve"}],
            [{"type":"trim_in","at_ms":1,"value":4}],
            [{"type":"seek","at_ms":1,"target":"unrelated page","value":100}],
            [{"type":"open","at_ms":1,"text":"typed text from elsewhere"}],
            [{"type":"open","at_ms":5},{"type":"submit","at_ms":1}],
            [{"type":"play","at_ms":0}] * 513,
        ):
            with self.subTest(event=bad[0]), self.assertRaises(DomainError):
                self.solo.submit(self.invite, self.cuts, bad)
        with self.assertRaises(DomainError) as denied:
            self.solo.public("x" * 43)
        self.assertEqual(denied.exception.status, 404)
        self.assertEqual(self.solo.public(self.invite)["status"], "active")
        self.assertIsNone(self.solo.export(self.created["id"])["review"])


if __name__ == "__main__":
    unittest.main()
