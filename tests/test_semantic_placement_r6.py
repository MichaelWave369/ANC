import unittest
from validation.semantic_placement_r6 import payload,PACKED_BYTES,BATCHES

class PlacementR6(unittest.TestCase):
    def test_exact_rounding_and_single_payload_limit(self):
        for arm,n in PACKED_BYTES.items():
            for count in BATCHES:
                r=payload(arm,count)
                self.assertEqual(r["aggregate_bytes"],n*count)
                self.assertLessEqual(r["aggregate_bytes"],r["aggregate_mib"]*1048576)
                self.assertGreater(r["aggregate_bytes"],(r["aggregate_mib"]-1)*1048576)
                self.assertEqual(r["individually_rounded_mib"],count)
            self.assertEqual(payload(arm,1)["aggregate_mib"],1)
    def test_batch_boundary(self):
        self.assertEqual([payload(a,9)["aggregate_mib"] for a in PACKED_BYTES],[2,1,1])
        self.assertEqual([payload(a,27)["aggregate_mib"] for a in PACKED_BYTES],[6,3,1])
    def test_invalid(self):
        for arm,n in (("unknown",1),("lexical",True),("lexical",0),("lexical",100)):
            with self.assertRaises(ValueError):payload(arm,n)
