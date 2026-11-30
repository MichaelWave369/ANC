import unittest
from validation.semantic_harbor_r9 import manifest,verify_archive,verify_replay
class HarborR9(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len(manifest()["stages"]),8)
    def test_archive_tamper(self):
        with self.assertRaises(ValueError):verify_archive(b"wrong",manifest()["stages"][0])
    def test_replay_tamper(self):
        with self.assertRaises(ValueError):verify_replay(b"wrong",manifest()["stages"][-1])
