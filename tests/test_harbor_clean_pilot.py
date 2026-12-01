import unittest
from validation.harbor_clean_baseline import PIN,TREE
from validation.harbor_clean_pilot import graph_for,receipts_for,BATCH_SCHEMA
from validation.harbor_controlled_p1 import source_index,smoke,select

class CleanPilot(unittest.TestCase):
    def setUp(self):
        self.rows={"a.py":b"def foo(): pass\n","b.py":b"def bar():\n    foo()\n"}
        self.task=dict(id="P01",symbol="foo",definition="a.py",prompt="Read.")
        self.idx,self.bodies=source_index(self.rows)
    def test_clean_graph_and_historical_default(self):
        old=smoke(self.task,self.idx,self.bodies)
        v,s=graph_for(self.task,self.idx,self.bodies,self.rows)
        self.assertEqual((v["source_commit"],v["source_tree"]),(PIN,TREE))
        self.assertEqual(s["full_paths"],["a.py","b.py"])
        with self.assertRaises(ValueError):select(v,self.task,self.idx,self.rows)
        with self.assertRaises(ValueError):graph_for(self.task,self.idx,self.bodies,self.rows,dict(old,origin="EXTERNAL_OPERATOR_SUPPLIED"))
        self.assertEqual(select(old,self.task,self.idx,self.rows)["full_paths"],s["full_paths"])
    def test_external_not_authenticated(self):
        v,_=graph_for(self.task,self.idx,self.bodies,self.rows)
        v.update(origin="EXTERNAL_OPERATOR_SUPPLIED",unresolved=[])
        _,s=graph_for(self.task,self.idx,self.bodies,self.rows,v)
        self.assertFalse(s["scanner_provenance_verified"])
        self.assertFalse(s["edge_bindings_verified"])
        address=v["nodes"][0]["address"]
        expected=self.idx[address]["blob_sha256"]
        self.assertIsNot(v["nodes"][0],self.idx[address])
        v["nodes"][0]["blob_sha256"]="0"*64
        self.assertEqual(self.idx[address]["blob_sha256"],expected)
        with self.assertRaises(ValueError):graph_for(self.task,self.idx,self.bodies,self.rows,v)
    def test_batch_pin(self):
        v=dict(schema=BATCH_SCHEMA,source_commit=PIN,source_tree=TREE,receipts=[{"task_id":"P01"}])
        self.assertEqual(receipts_for(v,[self.task]),v["receipts"])
        with self.assertRaises(ValueError):receipts_for(dict(v,source_tree="0"*40),[self.task])
