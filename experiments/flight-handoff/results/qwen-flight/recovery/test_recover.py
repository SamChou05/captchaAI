from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import recover


class ControlRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "study"
        self.hashes = recover.historical_hashes()

    def cli(self, cmd, *extra):
        return subprocess.run([sys.executable, str(recover.HERE / "recover.py"), cmd,
                               "--root", str(self.root), *extra], capture_output=True, text=True)

    def test_exact_empty_restore_idempotent_verify_and_deterministic_repack(self):
        self.assertFalse(self.root.exists())
        self.assertEqual(self.cli("restore").returncode, 0)
        files = [p for p in self.root.rglob("*") if p.is_file()]
        self.assertEqual({p.relative_to(self.root).as_posix() for p in files}, set(self.hashes))
        times = [p.stat().st_mtime_ns for p in files]
        self.assertEqual(self.cli("verify").returncode, 0)
        self.assertEqual(self.cli("restore").returncode, 0)
        self.assertEqual(times, [p.stat().st_mtime_ns for p in files])
        other = self.work / "copy.zip"
        self.assertEqual(self.cli("pack", "--bundle", str(other)).returncode, 0)
        self.assertEqual(other.read_bytes(), recover.DEFAULT_BUNDLE.read_bytes())
        other.write_bytes(b"existing output")
        self.assertNotEqual(self.cli("pack", "--bundle", str(other)).returncode, 0)
        self.assertEqual(other.read_bytes(), b"existing output")

    def test_existing_mismatch_checked_before_any_member_is_installed(self):
        key = next(reversed(self.hashes))
        bad = self.root / key
        bad.parent.mkdir(parents=True)
        bad.write_bytes(b"local file")
        self.assertNotEqual(self.cli("restore").returncode, 0)
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [bad])
        self.assertEqual(bad.read_bytes(), b"local file")
        bad.unlink()
        self.assertNotEqual(self.cli("verify").returncode, 0)

    def test_symlink_destinations_do_not_receive_files(self):
        outside = self.work / "outside"
        outside.mkdir()
        target = self.root / "adapters"
        target.mkdir(parents=True)
        (target / recover.ADAPTERS[0]).symlink_to(outside, target_is_directory=True)
        self.assertNotEqual(self.cli("restore").returncode, 0)
        self.assertEqual(list(outside.iterdir()), [])
        (target / recover.ADAPTERS[0]).unlink()
        self.assertEqual(self.cli("restore").returncode, 0)
        leaf = self.root / next(iter(self.hashes))
        leaf.unlink()
        external_file = outside / "saved"
        external_file.write_bytes(b"keep")
        leaf.symlink_to(external_file)
        self.assertNotEqual(self.cli("restore").returncode, 0)
        self.assertEqual(external_file.read_bytes(), b"keep")

    def test_unexpected_archive_member_is_rejected_before_creating_study_root(self):
        other = self.work / "bad.zip"
        other.write_bytes(recover.DEFAULT_BUNDLE.read_bytes())
        with ZipFile(other, "a") as archive:
            archive.writestr("../unlisted-file", b"extra")
        self.assertNotEqual(self.cli("restore", "--bundle", str(other)).returncode, 0)
        self.assertFalse(os.path.lexists(self.root))


if __name__ == "__main__":
    unittest.main()
