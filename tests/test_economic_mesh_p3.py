import json
import unittest

from anc.integrations.economic_pocket_p2 import SnapshotContext, SCHEMA, parse_snapshot
from anc.integrations.economic_mesh_p3 import build_mesh, capacity, Flow
from validation.economic_mesh_p3 import PREFIXES, LEAVES, fixture, flat_query, report, SEEDS

A,B,C,D = ("root/1/1/1","root/1/1/2","root/2/1/1","root/9/9/9")


def small():
    def event(id,payer,payee,amount,delivery):
        return dict(event_id=id,payer=payer,payee=payee,occurred_at=150,observed_at=160,
                    amount_atomic=amount,delivery=delivery,source_ref="fixture",source_digest="a"*64)
    data=dict(schema=SCHEMA,window_start=100,window_end=200,as_of=210,
              coverage=[dict(pocket=p,state="reported_partial" if p!=D else "unknown") for p in (A,B,C,D)],
              events=[event("1",A,B,"10","reported_delivered"),
                      event("2",B,C,"20","reported_not_delivered"),
                      event("3",C,A,None,"unknown")])
    return json.dumps(data).encode(),SnapshotContext(100,200,210,(A,B,C,D))


class MeshTests(unittest.TestCase):
    def test_cross_boundary_and_unknown_amount(self):
        wire,ctx=small()
        m=build_mesh(wire,context=ctx)
        root=m.query("root")
        self.assertEqual(root.internal,Flow(3,2,1,30,1,1,1))
        self.assertEqual(root.incoming,Flow())
        self.assertEqual(root.outgoing,Flow())
        self.assertEqual((root.reported_partial_leaves,root.unknown_leaves,root.unscoped_leaves),(3,1,725))
        group=m.query("root/1")
        self.assertEqual(group.internal.known_amount_sum,10)
        self.assertEqual(group.outgoing.known_amount_sum,20)
        self.assertEqual(group.incoming.unknown_amount_events,1)
        self.assertEqual(group.known_reported_net,-20)
        self.assertFalse(group.complete)
        self.assertFalse(m.authority_granted)
        self.assertFalse(m.real_funds)

    def test_unallocated_and_unknown_are_distinct(self):
        wire,ctx=small()
        m=build_mesh(wire,context=ctx)
        self.assertEqual(m.query(D).unknown_leaves,1)
        self.assertEqual(m.query("root/8/8/8").unscoped_leaves,1)
        self.assertNotIn("root/8/8/8",m.nodes)
        self.assertFalse(m.query("root/8").complete)

    def test_all_prefixes_match_independent_flat_scan(self):
        for seed in SEEDS:
            wire,ctx=fixture(seed)
            m=build_mesh(wire,context=ctx)
            data=parse_snapshot(wire,context=ctx).to_payload()
            for p in PREFIXES:
                self.assertEqual(m.query(p),flat_query(data,p),p)
            self.assertEqual(len(PREFIXES),820)

    def test_conservation_at_each_depth(self):
        wire,ctx=fixture(369)
        m=build_mesh(wire,context=ctx)
        root=m.query("root")
        for depth in range(4):
            nodes=[m.query(p) for p in PREFIXES if p.count("/")==depth]
            self.assertEqual(sum(n.capacity for n in nodes),729)
            self.assertEqual(sum(n.known_reported_net for n in nodes),0)
            self.assertEqual(sum(n.incoming.events for n in nodes),sum(n.outgoing.events for n in nodes))
            self.assertEqual(sum(n.internal.events+n.outgoing.events for n in nodes),root.internal.events)
            self.assertEqual(sum(n.internal.known_amount_sum+n.outgoing.known_amount_sum for n in nodes),root.internal.known_amount_sum)
            self.assertEqual(sum(n.internal.unknown_amount_events+n.outgoing.unknown_amount_events for n in nodes),root.internal.unknown_amount_events)
            self.assertEqual(sum(n.unknown_leaves for n in nodes),root.unknown_leaves)

    def test_full_729_address_scope(self):
        wire,ctx=fixture(693,scoped=729,count=729)
        m=build_mesh(wire,context=ctx)
        self.assertEqual(len(m.nodes),820)
        self.assertEqual(m.query("root").unscoped_leaves,0)
        self.assertFalse(m.query("root").complete)
        self.assertEqual(m.query("root").internal.events,729)

    def test_exact_sum_beyond_uint256(self):
        wire,ctx=small()
        data=json.loads(wire)
        for e in data["events"]:
            e["amount_atomic"]=str(2**256-1)
        m=build_mesh(json.dumps(data).encode(),context=ctx)
        self.assertEqual(m.query("root").internal.known_amount_sum,3*(2**256-1))

    def test_invalid_input_revalidated_and_immutable(self):
        wire,ctx=small()
        m=build_mesh(wire,context=ctx)
        with self.assertRaises(TypeError):
            m.nodes[A]=None
        for path in ("root/0","root/1/1/1/1","root/01",None):
            with self.assertRaises(ValueError):
                capacity(path)
        data=json.loads(wire)
        data["events"].append(data["events"][0])
        with self.assertRaises(ValueError):
            build_mesh(json.dumps(data).encode(),context=ctx)

    def test_deterministic_report_and_visit_bound(self):
        a=report()
        self.assertEqual(a,report())
        for run in a["runs"]:
            self.assertTrue(run["oracle_match"])
            self.assertEqual(run["coverage_visits"],4*81)
            self.assertLessEqual(run["event_visits"],7*369)
            self.assertEqual(run["queries"],820)


if __name__=="__main__":
    unittest.main()
