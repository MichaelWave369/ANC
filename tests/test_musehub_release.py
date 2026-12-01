import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from validation.musehub_release import PIN, inventory, manifest_bytes, prepare
from validation.harbor_controlled_p0 import git, sha

ROOT = Path(__file__).resolve().parents[1]

class MuseHubRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.manifest = inventory(ROOT)
        cls.raw = manifest_bytes(cls.manifest)

    def test_pinned_scope_is_complete(self):
        expected = git(ROOT, "ls-tree", "-r", "-z", "--full-tree", PIN)
        self.assertEqual(len(self.rows), len(expected.split(b"\0"))-1)
        self.assertGreater(len(self.rows), 308)
        self.assertTrue({"README.md", "LICENSE", "LICENSE_HISTORY.md"} <= self.rows.keys())
        self.assertEqual(self.manifest["source_commit"], PIN)
        self.assertFalse(self.manifest["rights_review_complete"])
        self.assertFalse(self.manifest["historical_git_objects_included"])

    def test_fresh_root_commit_exact_tree_and_no_history(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            manifest = d/"manifest.json"
            manifest.write_bytes(self.raw)
            out = d/"release"
            # Synthetic operator approval for CI only; not rights clearance.
            result = prepare(ROOT, manifest, sha(self.raw), out, "CI fixture", "fixture@example.invalid")
            self.assertEqual(result["root_commits"], 1)
            self.assertEqual(git(out, "rev-parse", "HEAD^{tree}").decode().strip(),
                             self.manifest["source_tree"])
            self.assertEqual(git(out, "rev-list", "--parents", "HEAD").decode().split(),
                             [result["release_commit"]])
            self.assertFalse(result["publication_performed"])
            self.assertFalse(result["independently_verified_rights"])
            self.assertEqual(git(out, "remote").strip(), b"")
            absent = subprocess.run(["git", "-C", str(out), "cat-file", "-e", PIN],
                                    capture_output=True)
            self.assertNotEqual(absent.returncode, 0)
            for path, (_, _, raw) in self.rows.items():
                self.assertEqual((out/path).read_bytes(), raw, path)
            with self.assertRaises(FileExistsError):
                prepare(ROOT, manifest, sha(self.raw), out, "CI fixture", "fixture@example.invalid")

    def test_manifest_tampering_and_missing_approval_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            m = d/"manifest.json"
            m.write_bytes(self.raw)
            with self.assertRaises(ValueError):
                prepare(ROOT, m, "0"*64, d/"bad", "CI fixture", "fixture@example.invalid")
            self.assertFalse((d/"bad").exists())
            altered = json.loads(self.raw)
            altered["rights_review_complete"] = True
            m.write_bytes(manifest_bytes(altered))
            with self.assertRaises(ValueError):
                prepare(ROOT, m, sha(m.read_bytes()), d/"bad", "CI fixture", "fixture@example.invalid")
            self.assertFalse((d/"bad").exists())
