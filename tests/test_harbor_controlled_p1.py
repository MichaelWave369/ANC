import copy
import unittest
from validation.harbor_controlled_p1 import source_index,smoke,validate,select,load

class ControlledP1(unittest.TestCase):
    def setUp(self):
        self.rows={"a.py":b"def foo(): pass\n","b.py":b"def bar():\n    foo()\n","c.py":b"def baz():\n    bar()\n"}
        self.task={"id":"P01","symbol":"foo","definition":"a.py"}
        self.idx,self.bodies=source_index(self.rows)
        self.v=smoke(self.task,self.idx,self.bodies)
    def test_smoke_is_not_semantic(self):
        s=select(self.v,self.task,self.idx,self.rows)
        self.assertEqual(s["full_paths"],["a.py","b.py"])
        self.assertEqual(s["bounded_paths"],s["full_paths"])
        self.assertFalse(s["graph_complete_claimed"])
        self.assertFalse(s["edge_bindings_verified"])
    def test_source_and_graph_mutations(self):
        for field,value in (("source_commit","0"*40),("source_tree","0"*40),("task_id","P02"),
                            ("depth",True),("direction","callee_to_caller"),("truncated",0)):
            v=dict(self.v,**{field:value})
            with self.assertRaises(ValueError):validate(v,self.task,self.idx)
        for mutation in ("hash","line","duplicate","dangling","disconnected"):
            v=copy.deepcopy(self.v)
            if mutation=="hash":v["nodes"][0]["blob_sha256"]="0"*64
            if mutation=="line":v["nodes"][0]["line"]=True
            if mutation=="duplicate":v["edges"]+=v["edges"]
            if mutation=="dangling":v["edges"].append(["missing",v["focus"]])
            if mutation=="disconnected":v["edges"]=[]
            with self.assertRaises(ValueError):validate(v,self.task,self.idx)
    def test_partial_graph_retained(self):
        v=dict(self.v,truncated=True,unresolved=[])
        self.assertFalse(select(v,self.task,self.idx,self.rows)["graph_complete_claimed"])
    def test_root_over_budget(self):
        rows={"a.py":b"def foo(): pass\n#"+b"x"*33000}
        idx,bodies=source_index(rows)
        v=smoke(self.task,idx,bodies)
        self.assertFalse(select(v,self.task,idx,rows)["root_fits"])
    def test_strict_json(self):
        for raw in (b'{"x":1,"x":2}',b'{"x":NaN}',b''):
            with self.assertRaises(ValueError):load(raw)

    def test_smoke_receipt_mutation_cannot_change_reference_index(self):
        node=self.v["nodes"][0]
        address=node["address"]
        original=dict(self.idx[address])
        self.assertIsNot(node,self.idx[address])
        node["blob_sha256"]="0"*64
        self.assertEqual(self.idx[address],original)
        with self.assertRaises(ValueError):validate(self.v,self.task,self.idx)
        fresh=smoke(self.task,self.idx,self.bodies)
        self.assertEqual(select(fresh,self.task,self.idx,self.rows)["full_paths"],["a.py","b.py"])
