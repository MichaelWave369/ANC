import copy
import json
from pathlib import Path
import unittest
from validation.semantic_graph_r2 import load, validate

FIXTURE=Path(__file__).resolve().parents[1]/"validation/fixtures/muse_fixture_graph_r2.json"
class GraphR2(unittest.TestCase):
    def setUp(self):
        self.v=load(FIXTURE.read_bytes())
    def test_actual_observation(self):
        r=validate(self.v)
        self.assertEqual((r["nodes"],r["edges"],r["counts"]["total"]),(27,27,26))
        self.assertEqual(r["counts"]["byDistance"],{"1":23,"2":3})
        self.assertEqual(len(r["caller_files"]),16)
        self.assertEqual(len(r["test_named_but_not_test_flag"]),3)
    def test_malformed_observations(self):
        mutations=[
            lambda v:v.update(source_commit="a"*40),
            lambda v:v["graph"].update(truncated=True),
            lambda v:v["graph"].update(unresolved=["unknown"]),
            lambda v:v["graph"]["edges"].append([1,0]),
            lambda v:v["graph"]["edges"].append([599,0]),
            lambda v:v["graph"]["nodes"][1].update(distance=2),
            lambda v:v["graph"]["nodes"][1].update(id=True),
            lambda v:v["graph"]["nodes"][1].update(file="../escape.py"),
            lambda v:v["graph"]["nodes"][1].update(address=v["graph"]["focus"]),
            lambda v:v["graph"]["counts"].update(total=27),
            lambda v:v["graph"]["edges"].remove([1,0]),
            lambda v:v["graph"]["nodes"][1].update(id=0),
        ]
        for change in mutations:
            v=copy.deepcopy(self.v);change(v)
            with self.assertRaises(ValueError):validate(v)
    def test_strict_json(self):
        for b in (b'{"x":1,"x":2}',b'{"x":NaN}',b" "*262145):
            with self.assertRaises(ValueError):load(b)
