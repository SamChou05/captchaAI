from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from .media import MediaError, ffmpeg_executable, load_manifest, render_film
else:
    from media import MediaError, ffmpeg_executable, load_manifest, render_film


ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "static" / "media"


def grayscale_frames(path):
    # A tiny downsampled decoded frame is sufficient to distinguish these three shots.
    size = 32 * 18
    raw = subprocess.check_output([ffmpeg_executable(), "-nostdin", "-v", "error", "-threads", "2",
                                   "-i", str(path), "-an", "-vf", "scale=32:18,format=gray",
                                   "-f", "rawvideo", "-"])
    return [raw[n:n + size] for n in range(0, len(raw), size)]


def mean_error(first, second):
    return sum(abs(x - y) for x, y in zip(first, second)) / len(first)


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest(ROOT / "manifest.json", MEDIA)
        self.export = {
            "run": {"id": "frame-test", "status": "complete"},
            "manifest": self.manifest, "review": {"decision": "approve", "note": ""},
            "timeline": [{"clip_id": "ocean", "in_ms": 1000, "out_ms": 2000},
                         {"clip_id": "castle", "in_ms": 500, "out_ms": 1500}],
        }

    def test_approved_film_frame_order_duration_and_concurrent_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            with ThreadPoolExecutor(max_workers=3) as pool:
                files = list(pool.map(lambda _: render_film(self.export, MEDIA, directory), range(3)))
            self.assertEqual(len(set(files)), 1)
            self.assertEqual(list(Path(directory).glob("*.mp4")), [files[0]])
            frames = grayscale_frames(files[0])
            self.assertEqual(len(frames), 48)
            sources = {c["id"]: MEDIA / Path(c["src"]).name for c in self.manifest["clips"]}
            ocean = grayscale_frames(sources["ocean"])[24 + 6]
            castle = grayscale_frames(sources["castle"])[12 + 6]
            self.assertLess(mean_error(frames[6], ocean), 5)
            self.assertLess(mean_error(frames[24 + 6], castle), 5)
            self.assertGreater(mean_error(frames[6], castle), 10)
            self.assertGreater(mean_error(frames[24 + 6], ocean), 10)

    def test_rejects_unapproved_or_unverifiable_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            for key, value in [("run", {"id": "test", "status": "active"}), ("review", {"decision": "revise"}),
                               ("timeline", [{"clip_id": "ocean", "in_ms": 9000, "out_ms": 100}])]:
                with self.subTest(key=key), self.assertRaises(MediaError):
                    render_film(dict(self.export, **{key: value}), MEDIA, directory)
            for src in ["/media/../manifest.json", "https://example.org/clip.mp4", "/media/mutable.mp4"]:
                clone = deepcopy(self.export)
                clone["manifest"]["clips"][1]["src"] = src
                with self.subTest(src=src), self.assertRaises(MediaError):
                    render_film(clone, MEDIA, directory)
            clone = deepcopy(self.export)
            clip = clone["manifest"]["clips"][1]
            clip["sha256"] = clip["sha256"][:16] + "0" * 48
            with self.assertRaises(MediaError):
                render_film(clone, MEDIA, directory)
            self.assertEqual(list(Path(directory).glob("*.mp4")), [])


if __name__ == "__main__":
    unittest.main()
