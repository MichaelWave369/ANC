import json
import unittest
from dataclasses import replace
from itertools import product

from anc.integrations.economic_pocket_p2 import (
    SCHEMA, MAX_WIRE, MAX_EVENTS, SnapshotContext, leaf_path, ancestors, parse_snapshot,
)

A,B,C = ("root/1/1/1","root/9/9/9","root/1/2/3")
CTX = SnapshotContext(100,200,210,(A,B,C))


def event(event_id="r1", **changes):
    e = dict(event_id=event_id,payer=A,payee=B,occurred_at=150,observed_at=205,
             amount_atomic="369",delivery="reported_delivered",
             source_ref="fixture-source",source_digest="a"*64)
    e.update(changes)
    return e


def payload():
    return dict(schema=SCHEMA,window_start=100,window_end=200,as_of=210,
                coverage=[dict(pocket=A,state="reported_partial"),
                          dict(pocket=B,state="reported_partial"),
                          dict(pocket=C,state="unknown")],
                events=[event()])


def parse(p=None,context=CTX):
    return parse_snapshot(json.dumps(payload() if p is None else p).encode(),context=context)


class PocketContractTests(unittest.TestCase):
    def test_complete_address_space_and_ancestors(self):
        leaves={leaf_path(*p) for p in product(range(1,10),repeat=3)}
        self.assertEqual(len(leaves),729)
        self.assertEqual(ancestors(A),("root","root/1","root/1/1",A))
        for args in ((0,1,1),(True,1,1),(1,1),(1,1,10)):
            with self.assertRaises(ValueError):
                leaf_path(*args)

    def test_sparse_cross_pocket_snapshot_never_authorizes(self):
        s=parse()
        self.assertFalse(s.authority_granted)
        self.assertFalse(s.evidence_verified)
        self.assertFalse(s.real_funds)
        self.assertEqual(s.to_payload()["events"][0]["payer"],A)
        self.assertEqual(s.to_payload()["events"][0]["payee"],B)

    def test_unknown_is_not_zero_or_verified_failure(self):
        p=payload()
        p["events"]=[event(amount_atomic=None,delivery="unknown")]
        out=parse(p).to_payload()
        self.assertIsNone(out["events"][0]["amount_atomic"])
        self.assertEqual(out["events"][0]["delivery"],"unknown")
        p["events"]=[]
        self.assertEqual(parse(p).to_payload()["events"],[])
        self.assertIn(dict(pocket=C,state="unknown"),parse(p).to_payload()["coverage"])

    def test_deterministic_normalization_and_snapshot_isolation(self):
        p=payload()
        p["events"].append(event("r2",source_ref="same-source"))
        s=parse(p)
        p["events"].reverse()
        p["coverage"].reverse()
        self.assertEqual(s,parse(p))
        p["events"][0]["amount_atomic"]="1"
        self.assertNotEqual(s.snapshot_digest,parse(p).snapshot_digest)
        copy=s.to_payload()
        copy["events"].clear()
        self.assertEqual(len(s.to_payload()["events"]),2)

    def test_coverage_explicit_and_independent(self):
        for c in ([],payload()["coverage"][:-1],
                  [payload()["coverage"][0]]*3,
                  [*payload()["coverage"][:2],dict(pocket=C,state="complete")],
                  [*payload()["coverage"][:2],dict(pocket="root/2/2/2",state="unknown")]):
            with self.assertRaises(ValueError):
                parse({**payload(),"coverage":c})
        with self.assertRaises(ValueError):
            parse(context=replace(CTX,pockets=(A,A,C)))

    def test_event_scope_and_time_boundaries(self):
        for changes in ({"payee":C},{"payee":A},{"payer":"root/1"},
                        {"occurred_at":99},{"occurred_at":200},
                        {"observed_at":149},{"observed_at":211},{"observed_at":True}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                parse({**payload(),"events":[event(**changes)]})
        with self.assertRaises(ValueError):
            parse(context=replace(CTX,as_of=211))

    def test_exact_integer_amount_and_provenance(self):
        for changes in ({"amount_atomic":"0"},{"amount_atomic":369},
                        {"amount_atomic":"01"},{"amount_atomic":str(2**256)},
                        {"source_digest":"bad"},{"source_ref":"https://example.com"},
                        {"delivery":"verified"},{"delivery":True}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                parse({**payload(),"events":[event(**changes)]})
        parse({**payload(),"events":[event(amount_atomic=str(2**256-1))]})

    def test_duplicate_and_authority_injection(self):
        for p in ({**payload(),"authority_granted":True},
                  {**payload(),"events":[event(),event(amount_atomic="1")]},
                  {**payload(),"events":[event(risk_label=True)]},
                  {**payload(),"events":[event(asset="USDC")]}):
            with self.assertRaises(ValueError):
                parse(p)

    def test_wire_limits_and_malformed_json(self):
        for wire in (b'{"schema":"x","schema":"y"}',b'{"x":NaN}',b"\xff",
                     b"x"*(MAX_WIRE+1),b"["*2000+b"]"*2000,b""):
            with self.assertRaises(ValueError):
                parse_snapshot(wire,context=CTX)
        with self.assertRaises(ValueError):
            parse({**payload(),"events":[{}]*(MAX_EVENTS+1)})


if __name__ == "__main__":
    unittest.main()
