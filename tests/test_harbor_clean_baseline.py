import json
import unittest
from pathlib import Path
from validation.harbor_clean_baseline import PIN,TREE,PROTOCOL,EXCLUDED,inventory
from validation.harbor_controlled_p0 import PIN as HISTORICAL_PIN

class CleanBaseline(unittest.TestCase):
    def test_new_pin_not_historical(self):
        p=json.loads(PROTOCOL.read_bytes())
        self.assertNotEqual(PIN,HISTORICAL_PIN)
        self.assertEqual(p["historical_protocol_commit"],HISTORICAL_PIN)
        self.assertEqual(p["source"]["tree"],TREE)
        self.assertEqual(len(set(EXCLUDED)),14)
        self.assertFalse(p["quality_evaluation_authorized"])
    def test_pinned_corpus(self):
        rows,excluded,tracked=inventory(Path(__file__).resolve().parents[1])
        self.assertEqual((len(rows),len(excluded),tracked),(113,14,308))
        self.assertEqual(sum(map(len,rows.values())),511322)
        self.assertFalse(set(rows)&set(EXCLUDED))
        tasks=json.loads(PROTOCOL.read_bytes())["pilot_tasks"]
        self.assertTrue(all(t["definition"] in rows for t in tasks))
