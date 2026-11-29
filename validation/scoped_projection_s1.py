"""S1 independent flat oracle, full-report compatibility and size study."""
from __future__ import annotations

import argparse
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from anc.integrations import economic_backend_r7c as api
from anc.integrations.economic_pocket_p2 import parse_snapshot
from anc.integrations.economic_projection_s1 import analyze_projection, SCHEMA
from validation.economic_mesh_p3 import fixture, flat_query, PREFIXES, SEEDS
from validation.rust_benchmark_r9a import canonical, digest

class Contract(unittest.TestCase):
    def test_selection_rejections(self):
        w,c=fixture(369,scoped=9,count=9)
        for q in ((), ("root",)*2, tuple(PREFIXES[:28]), ["root"], ("root/0",),
                  ("root/1/1/1/1",), ("root/1\n",), ("ROOT",), (True,), ("root/*",)):
            for b in ("python","rust"):
                with self.assertRaises(ValueError):
                    analyze_projection(w,context=c,prefixes=q,backend=b)

    def test_no_fallback(self):
        w,c=fixture(369,scoped=9,count=9)
        with patch.object(api,"_native",side_effect=api.NativeUnavailable("absent")), \
             patch("anc.integrations.economic_projection_s1.build_mesh",side_effect=AssertionError("fallback")):
            with self.assertRaises(api.NativeUnavailable):
                analyze_projection(w,context=c,prefixes=("root",),backend="rust")
        with self.assertRaises(ValueError):
            analyze_projection(w,context=c,prefixes=("root",),backend="auto")

    def test_invalid_whole_input(self):
        w,c=fixture(369,scoped=9,count=9)
        data=json.loads(w)
        data["events"][-1]["amount_atomic"]="0"
        with self.assertRaises(ValueError):
            analyze_projection(json.dumps(data).encode(),context=c,prefixes=("root/9/9/9",),backend="python")

def run(native=False):
    rows=[]
    for seed in SEEDS:
        for scoped,count in ((9,9),(81,369),(729,4096)):
            w,c=fixture(seed,scoped=scoped,count=count)
            if count==4096:
                data=json.loads(w)
                for e in data["events"]:e["amount_atomic"]=str(2**256-1)
                w=json.dumps(data).encode("ascii")
            data=parse_snapshot(w,context=c).to_payload()
            full=api.analyze_snapshot(w,context=c,backend="python")
            if native:assert api.analyze_snapshot(w,context=c,backend="rust")==full
            for q in (("root",), tuple(reversed(PREFIXES[1:10])), tuple(reversed(c.pockets[:min(27,scoped)]))):
                p=analyze_projection(w,context=c,prefixes=q,backend="python")
                assert p["schema"]==SCHEMA and p["snapshot_digest"]==full["digest"]
                assert p["requested_prefixes"]==sorted(q)
                assert set(p["prefixes"])==set(q)
                assert p["prefixes"]=={k:full["prefixes"][k] for k in q}
                assert p["prefixes"]=={k:api._prefix_row(flat_query(data,k)) for k in q}
                assert set(p)=={"schema","snapshot_digest","requested_prefixes","prefixes","projection_complete",
                                "authority_granted","evidence_verified","real_funds"}
                assert all(p[k] is False for k in ("projection_complete","authority_granted","evidence_verified","real_funds"))
                assert analyze_projection(w,context=c,prefixes=tuple(reversed(q)),backend="python")==p
                if native:assert analyze_projection(w,context=c,prefixes=q,backend="rust")==p
                rows.append(dict(seed=seed,events=count,requested=len(q),full_bytes=len(canonical(full)),
                                 projection_bytes=len(canonical(p)),projection_sha256=digest(p)))
            # Explicit unknown and unscoped leaf controls, no implicit expansion.
            if scoped==9:
                unknown=data["coverage"][-1]["pocket"]
                unscoped=next(k for k in PREFIXES if k.count("/")==3 and k not in c.pockets)
                p=analyze_projection(w,context=c,prefixes=(unknown,unscoped),backend="python")
                assert p["prefixes"][unknown]["unknown_leaves"]==1
                assert p["prefixes"][unscoped]["unscoped_leaves"]==1
                assert len(p["prefixes"])==2
                if native:assert analyze_projection(w,context=c,prefixes=(unknown,unscoped),backend="rust")==p
    if native:
        import _anc_native as n
        w,c=fixture(369,scoped=9,count=9)
        cb=api._context_bytes(c)
        for q in (b"",b"root\n",b"root\nroot",b"root/0",b"root/1/1/1/1",b"\xff",
                  "\n".join(PREFIXES[:28]).encode(),b"x"*297):
            try:n.analyze_projection(w,cb,q)
            except ValueError:pass
            else:raise AssertionError("native accepted invalid query")
        data=json.loads(w);data["events"][-1]["amount_atomic"]="0"
        try:n.analyze_projection(json.dumps(data).encode(),cb,b"root/9/9/9")
        except ValueError:pass
        else:raise AssertionError("native accepted invalid snapshot")
    return dict(schema="phi369.anc.projection.s1.study.v1",native=native,rows=rows,
                authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--native",action="store_true");a=p.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contract))
    if not result.wasSuccessful():raise SystemExit(1)
    print(json.dumps(run(a.native),sort_keys=True,indent=2))
