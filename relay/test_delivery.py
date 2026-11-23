from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

if __package__:
    from .delivery import bundle
    from .engine import Engine
    from .media import MediaError, load_manifest
    from .solo import Solo
else:
    from delivery import bundle
    from engine import Engine
    from media import MediaError, load_manifest
    from solo import Solo


ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "static" / "media"


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = load_manifest(ROOT / "manifest.json", MEDIA)
        self.engine = Engine(self.root / "relay.sqlite", self.manifest)
        self.solo = Solo(self.root / "relay.sqlite", self.manifest)

    def finish_relay(self):
        run = self.engine.create_run("A complete project")
        visited = set()
        revision = False
        for i in range(14):
            visitor = "unique" + str(i)
            assignment = self.engine.claim("publisher", visitor)
            kind, data = assignment["kind"], assignment["input"]
            if kind == "trim":
                clip = data["clip"]["id"]
                start = 500 if clip in visited else 0
                result = {"in_ms":start, "out_ms":start + 500}
                visited.add(clip)
            elif kind == "compare":
                result = {"candidate_id":data["candidates"][1]["id"]}
            elif kind == "sequence":
                result = {"order":["ocean", "castle"] if revision else ["helicopter","castle","ocean"]}
            elif revision:
                result = {"decision":"approve", "note":"Ready"}
            else:
                result = {"decision":"revise", "note":"Open with the ocean clip"}
                revision = True
            receipt = self.engine.submit(assignment["token"], visitor, result, [])
            if receipt["run_complete"]:
                break
        self.assertTrue(receipt["run_complete"])
        return self.engine.export(run["id"])

    def assert_contents(self, record, path):
        with ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(json.loads(archive.read("trace.json")), record)
            self.assertEqual(json.loads(archive.read("manifest.json")), record["manifest"])
            self.assertEqual(json.loads(archive.read("edit.json"))["timeline"], record["timeline"])
            media_files = set()
            for clip in self.manifest["clips"]:
                for url, checksum in (("src", "sha256"), ("poster", "poster_sha256")):
                    name = clip[url].lstrip("/")
                    media_files.add(name)
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), clip[checksum])
            self.assertEqual(set(archive.namelist()),
                             media_files | {"edit.json", "manifest.json", "trace.json", "film.mp4", "README.txt"})
            self.assertIn(b"ftyp", archive.read("film.mp4")[:32])

    def test_verified_relay_revision_and_cache_under_concurrency(self):
        record = self.finish_relay()
        self.assertEqual(record["timeline"], [{"clip_id":c,"in_ms":500,"out_ms":1000} for c in ("ocean","castle")])
        with ThreadPoolExecutor(max_workers=3) as pool:
            paths = list(pool.map(lambda _: bundle(record, MEDIA, self.root), range(3)))
        self.assertEqual(len(set(paths)), 1)
        self.assertEqual(list(self.root.glob("*.zip")), [paths[0]])
        self.assert_contents(record, paths[0])
        mtime = paths[0].stat().st_mtime_ns
        self.assertEqual(bundle(record, MEDIA, self.root).stat().st_mtime_ns, mtime)
        for narrow_case in ("alternate", "revision", "attempt", "secret"):
            broken = deepcopy(record)
            if narrow_case == "alternate":
                broken["timeline"][0].update(in_ms=0, out_ms=500)
            elif narrow_case == "revision":
                task = next(t for t in broken["tasks"] if t["kind"] == "sequence" and "feedback" in t["input"])
                task["input"]["previous_order"].reverse()
            elif narrow_case == "attempt":
                broken["attempts"][0]["result"]["in_ms"] = 50
            else:
                broken["attempts"][0]["token"] = "test_only"
            with self.subTest(case=narrow_case), self.assertRaises(MediaError):
                bundle(broken, MEDIA, self.root)

    def test_solo_bundle_and_mismatched_bounds(self):
        created = self.solo.create("A solo comparison")
        with self.assertRaises(MediaError):
            bundle(self.solo.export(created["id"]), MEDIA, self.root)
        self.solo.submit(created["invite"], [{"clip_id":"helicopter","in_ms":0,"out_ms":500}], [])
        record = self.solo.export(created["id"])
        self.assert_contents(record, bundle(record, MEDIA, self.root))
        damaged = deepcopy(record)
        damaged["timeline"][0]["out_ms"] = 10
        with self.assertRaises(MediaError):
            bundle(damaged, MEDIA, self.root)


if __name__ == "__main__":
    unittest.main()
