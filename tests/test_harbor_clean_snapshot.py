import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from validation.harbor_clean_baseline import PIN, TREE, inventory
from validation.harbor_clean_snapshot import build, check_path, snapshot, verify, MANIFEST, NOTICES
from validation.harbor_controlled_p0 import sha

ROOT = Path(__file__).resolve().parents[1]

class CleanSnapshot(unittest.TestCase):
    def setUp(self):
        self.rows = {"anc/a.py": b"x = 1\n", "tests/test_a.py": b"assert True\n"}
        self.notices = {p: b"notice\n" for p in NOTICES}

    def test_determinism_and_scope(self):
        data, manifest = build(self.rows, self.notices)
        other, _ = build(dict(reversed(list(self.rows.items()))), self.notices)
        self.assertEqual(data, other)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(set(z.namelist()), {MANIFEST, *("source/" + p for p in self.rows),
                                                 *("review/" + p for p in NOTICES)})
            self.assertEqual(json.loads(z.read(MANIFEST)), manifest)
            for item in manifest["entries"]:
                raw = z.read(item["path"])
                self.assertEqual((len(raw), sha(raw)), (item["bytes"], item["sha256"]))
        self.assertFalse(manifest["publication_approved"])
        self.assertFalse(manifest["external_import_verified"])
        self.assertFalse(manifest["rights_review_complete"])

    def test_unsafe_names_and_scope(self):
        for name in ("../a.py", "/a.py", "a\\b.py", ".git/config", "a//b.py",
                     "C:/a.py", "con.py", "a./b.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_path(name)
        for rows in ({"a.py": b"a", "A.py": b"b"}, {"a.txt": b"a"},
                     {"a.py": b"\xff"}):
            with self.assertRaises(ValueError):
                build(rows, self.notices)
        with self.assertRaises(ValueError):
            build(self.rows, {})

    def test_tamper_rejected_without_extraction(self):
        data, _ = build(self.rows, self.notices)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "snapshot.zip"
            path.write_bytes(data)
            self.assertEqual(verify(path, data), sha(data))
            for bad in (data + b"extra", data[:-1], b"not a zip"):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    verify(path, data)
            self.assertEqual(list(Path(d).iterdir()), [path])

    def test_exact_pinned_snapshot(self):
        data, manifest = snapshot(ROOT)
        rows, _, _ = inventory(ROOT)
        self.assertEqual((manifest["source_commit"], manifest["source_tree"]), (PIN, TREE))
        self.assertEqual((manifest["source_files"], manifest["source_bytes"]), (113, 511322))
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(len(z.namelist()), 116)
            self.assertEqual({p: z.read("source/" + p) for p in rows}, rows)
            self.assertEqual(set(z.namelist()), {MANIFEST, *("source/" + p for p in rows),
                                                 *("review/" + p for p in NOTICES)})
