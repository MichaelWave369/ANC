import json
import unittest
from validation.harbor_controlled_p0 import lexical,pack,PIN,TREE,PROTOCOL

class ControlledP0(unittest.TestCase):
    def test_lexical_boundary_and_definition(self):
        rows={"a.py":b"def foo(): pass\n","b.py":b"foo()\n","c.py":b"# foobar _foo foo_\n"}
        self.assertEqual(lexical(rows,"foo","a.py"),["a.py","b.py"])
        for sym,path in (("foo.*","a.py"),("foo","c.py"),("foo","missing.py")):
            with self.assertRaises(ValueError):lexical(rows,sym,path)
    def test_framing(self):
        rows={"z.py":'# λ\n'.encode(),"a.py":b'line\r\n{"source":"x"}'}
        raw=pack(rows,["z.py","a.py"])
        self.assertEqual(raw,pack(rows,["a.py","z.py"]))
        self.assertEqual({v["path"]:v["source"].encode() for v in map(json.loads,raw.split(b"\n")[:-1])},rows)
        for paths in ([],["a.py","a.py"],["missing.py"]):
            with self.assertRaises(ValueError):pack(rows,paths)
    def test_protocol_remains_draft(self):
        v=json.loads(PROTOCOL.read_bytes())
        self.assertEqual((v["source"]["commit"],v["source"]["tree"]),(PIN,TREE))
        self.assertEqual(len(v["pilot_tasks"]),6)
        self.assertEqual(len({t["category"] for t in v["pilot_tasks"]}),6)
        self.assertEqual(v["confirmatory"]["count"],30)
        self.assertIsNone(v["confirmatory"]["model"])
        self.assertFalse(v["quality_evaluation_authorized"])
