import json
import unittest
from validation.semantic_context_r1 import PIN, TARGETS, measure, receipt

class SemanticContextTests(unittest.TestCase):
    def setUp(self):
        definition,anchors=TARGETS["fixture"]
        self.definition=definition
        self.anchors=list(anchors)
        self.rows={definition:b"def fixture(): pass\n", **{p:b"def test_example(): fixture()\n" for p in anchors},
                   "extra.py":b"# fixture mention only\n"}
    def test_comparison_and_anchor_gate(self):
        r=measure(self.rows,"fixture",self.anchors)
        self.assertEqual(r["lexical"]["files"],6)
        self.assertEqual(r["candidate"]["context_with_definition"]["files"],5)
        self.assertTrue(r["candidate"]["definition_added"])
        self.assertTrue(r["candidate"]["known_anchor_gate_passed"])
        self.assertFalse(measure(self.rows,"fixture",self.anchors[:1])["candidate"]["known_anchor_gate_passed"])
    def test_invalid_paths(self):
        for v in ([],["../outside.py"],[self.anchors[0]]*2,[None],{"path":"extra.py"}):
            with self.assertRaises(ValueError):measure(self.rows,"fixture",v)
    def test_stale_and_duplicate_receipts(self):
        v=dict(schema="phi369.anc.semantic-candidates.r1.v1",source_commit=PIN,target="fixture",paths=self.anchors)
        self.assertEqual(receipt(json.dumps(v).encode()),v)
        with self.assertRaises(ValueError):receipt(json.dumps(v|{"source_commit":"0"*40}).encode())
        with self.assertRaises(ValueError):receipt(b'{"target":"fixture","target":"fixture"}')
    def test_anchor_drift(self):
        self.rows[self.anchors[0]]=b"# fixture\n"
        with self.assertRaises(ValueError):measure(self.rows,"fixture")
