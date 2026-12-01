import unittest
from validation.active_scope_guard import hits

class ActiveScopeGuard(unittest.TestCase):
    def test_legacy_spellings(self):
        for word in ("HEMA"+"WIT", "Hema"+"vit", "TIE"+"KAT", "HQR"+"MA"):
            self.assertTrue(hits("README.md", word.encode()))
            self.assertTrue(hits(word+".py", b""))
            self.assertEqual(hits("LICENSE_HISTORY.md", word.encode()), [])
    def test_removed_import_and_binary(self):
        self.assertTrue(hits("x.py", b"from anc." + b"continuity import foo"))
        self.assertTrue(hits("x.png", b"\x89PNG"))
        self.assertEqual(hits("anc/core/models.py", b"risk signals"), [])

    def test_guard_and_test_source_do_not_self_flag(self):
        from pathlib import Path
        from validation import active_scope_guard
        root = Path(__file__).resolve().parents[1]
        for source in (Path(active_scope_guard.__file__), Path(__file__)):
            self.assertEqual(hits(source.relative_to(root).as_posix(), source.read_bytes()), [])
