import copy
from pathlib import Path
import unittest
from validation.semantic_graph_r2 import load
from validation.semantic_keyhole_r3 import prepare,select,study,POLICIES

FIXTURE=Path(__file__).resolve().parents[1]/"validation/fixtures/muse_fixture_graph_r2.json"

class KeyholeR3(unittest.TestCase):
    def setUp(self):
        self.v=load(FIXTURE.read_bytes())
        self.rows={n["file"]:b"x"*100 for n in self.v["graph"]["nodes"]}
        self.p=prepare(self.v,self.rows)
    def test_real_topology_full_budget(self):
        for policy in POLICIES:
            r=select(self.p,policy=policy,node_budget=27,byte_budget=1600)
            self.assertEqual((r["selected_nodes"],r["retained_observed_edges"],r["selected_source_bytes"]),(27,27,1600))
            self.assertEqual(r["selected_test_candidates"],7)
            self.assertTrue(r["observed_graph_complete_selected"])
    def test_budget_and_root(self):
        for policy in POLICIES:
            r=select(self.p,policy=policy,node_budget=3,byte_budget=200)
            self.assertLessEqual(r["selected_nodes"],3)
            self.assertLessEqual(r["selected_source_bytes"],200)
            self.assertFalse(r["observed_graph_complete_selected"])
            self.assertEqual(r["selected_order"][0],self.v["graph"]["focus"])
            r=select(self.p,policy=policy,node_budget=27,byte_budget=99)
            self.assertEqual(r["selected_nodes"],0)
            self.assertEqual(r["stop"],"BYTE_BUDGET")
    def test_order_independence(self):
        rev=copy.deepcopy(self.v)
        rev["graph"]["nodes"].reverse();rev["graph"]["edges"].reverse()
        q=prepare(rev,self.rows)
        for policy in POLICIES:
            self.assertEqual(select(q,policy=policy,node_budget=9,byte_budget=600),
                             select(self.p,policy=policy,node_budget=9,byte_budget=600))
    def test_expensive_bridge_blocks_cheap_descendant(self):
        # Synthetic cost perturbation of observed graph: node 25 depends on
        # node 4, same file. The whole-file cost must be charged before either.
        rows=dict(self.rows);rows["validation/admitted_reuse_s5b.py"]=b"x"*10000
        p=prepare(self.v,rows)
        for policy in POLICIES:
            r=select(p,policy=policy,node_budget=27,byte_budget=1600)
            self.assertEqual(r["selected_nodes"],24)
            self.assertEqual(len(r["omitted_observed_nodes"]),3)
            self.assertTrue(all("admitted_reuse" in a for a in r["omitted_observed_nodes"]))
    def test_cycle_and_shortcut(self):
        v=copy.deepcopy(self.v)
        # Root self-loop and a cycle between existing direct callers.
        # Shortest distances and all node counts remain unchanged.
        v["graph"]["edges"] += [[0,0],[1,2],[2,1]]
        p=prepare(v,self.rows)
        for policy in POLICIES:
            r=select(p,policy=policy,node_budget=27,byte_budget=1600)
            self.assertEqual((r["selected_nodes"],r["retained_observed_edges"]),(27,30))
            self.assertEqual(len(set(r["selected_order"])),27)
    def test_invalid_inputs(self):
        for kwargs in (dict(policy="oracle",node_budget=3,byte_budget=100),
                       dict(policy="locality",node_budget=True,byte_budget=100),
                       dict(policy="locality",node_budget=3,byte_budget=-1)):
            with self.assertRaises(ValueError):select(self.p,**kwargs)
        rows=dict(self.rows);rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):prepare(self.v,rows)
    def test_study(self):
        r=study(self.v,self.rows)
        self.assertEqual(len(r["cases"]),27)
        self.assertTrue(all(x["selected_source_bytes"]<=x["byte_budget"] for x in r["cases"]))
        self.assertFalse(r["source_revision_match_verified"])
