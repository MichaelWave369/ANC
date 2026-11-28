import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from anc.integrations.economic_lab import Intent, Lab, experiment


class EconomicLabTests(unittest.TestCase):
    def setUp(self):
        self.lab = Lab(":memory:", {"a": 10, "b": 0, "c": 0})
        self.addCleanup(self.lab.close)

    def test_transfer_and_conservation(self):
        self.assertEqual(self.lab.submit(Intent("1", "a", "b", 6)).disposition, "settled")
        self.assertEqual(self.lab.balances(), {"a": 4, "b": 6, "c": 0})
        self.assertTrue(self.lab.conserved())

    def test_replay_and_substitution(self):
        p = Intent("1", "a", "b", 3)
        self.lab.submit(p)
        self.assertEqual(self.lab.submit(p).disposition, "duplicate")
        self.assertEqual(self.lab.submit(Intent("1", "a", "c", 3)).reason, "id_conflict")
        self.assertEqual(self.lab.receipt_count(), 1)
        self.assertEqual(self.lab.balances()["a"], 7)

    def test_hard_controls(self):
        for p in (Intent("a", "a", "b", 11), Intent("b", "a", "b", 2, False),
                  Intent("c", "a", "b", 2, delivered=False),
                  Intent("d", "a", "missing", 2), Intent("e", "a", "a", 2),
                  Intent("f", "a", "b", True), Intent("g", "a", "b", -1),
                  Intent("h", "a", "b", 1.0), Intent("i", "a", "b", 0)):
            with self.subTest(p=p):
                self.assertEqual(self.lab.submit(p, advisory=True).disposition, "deny")
        self.assertEqual(self.lab.receipt_count(), 0)
        self.assertEqual(self.lab.balances()["a"], 10)

    def test_reopen_after_interruption_and_settlement(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lab.db"
            p = Intent("1", "a", "b", 8)
            lab = Lab(path, {"a": 10, "b": 0})
            try:
                with self.assertRaises(RuntimeError):
                    lab.submit(p, interrupt=True)
            finally:
                lab.close()
            lab = Lab(path)
            try:
                self.assertEqual(lab.balances(), {"a": 10, "b": 0})
                self.assertEqual(lab.receipt_count(), 0)
                self.assertEqual(lab.submit(p).disposition, "settled")
            finally:
                lab.close()
            lab = Lab(path)
            try:
                self.assertEqual(lab.submit(p).disposition, "duplicate")
                self.assertEqual(lab.balances(), {"a": 2, "b": 8})
                self.assertTrue(lab.conserved())
                with self.assertRaises(ValueError):
                    Lab(path, {"a": 100})
            finally:
                lab.close()

    def test_concurrent_overspend(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lab.db"
            Lab(path, {"a": 10, "b": 0, "c": 0}).close()
            def attempt(i):
                lab = Lab(path)
                try:
                    return lab.submit(Intent(str(i), "a", ("b", "c")[i], 8)).disposition
                finally:
                    lab.close()
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertCountEqual(pool.map(attempt, (0, 1)), ["settled", "deny"])
            lab = Lab(path)
            try:
                self.assertEqual(lab.balances()["a"], 2)
                self.assertEqual(lab.receipt_count(), 1)
                self.assertTrue(lab.conserved())
            finally:
                lab.close()

    def test_experiment_is_deterministic_and_reports_tradeoff(self):
        result = experiment()
        self.assertEqual(result, experiment())
        b, h = result["baseline"], result["heuristic"]
        self.assertEqual((b["honest_settled"], b["collusion_settled"]), (4, 5))
        self.assertEqual((h["honest_settled"], h["honest_reviewed"]), (3, 1))
        self.assertEqual((h["collusion_settled"], h["collusion_reviewed"]), (3, 2))
        self.assertTrue(b["conserved"] and h["conserved"])
        for arm in (b, h):
            for row in arm["rows"]:
                if row["label"] in {"unauthorized", "undelivered", "overspend", "substitution"}:
                    self.assertEqual(row["disposition"], "deny")
                if row["label"] == "replay":
                    self.assertEqual(row["disposition"], "duplicate")

    def test_review_does_not_mutate(self):
        self.lab.submit(Intent("1", "a", "b", 2), advisory=True)
        self.lab.submit(Intent("2", "b", "a", 2), advisory=True)
        before = self.lab.balances()
        self.assertEqual(self.lab.submit(Intent("3", "a", "b", 2), advisory=True).disposition,
                         "review")
        self.assertEqual(self.lab.balances(), before)
        self.assertEqual(self.lab.receipt_count(), 2)


if __name__ == "__main__":
    unittest.main()
