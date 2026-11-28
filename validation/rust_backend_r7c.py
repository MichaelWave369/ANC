"""R7c application-facing backend contract, no implicit fallback."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from anc.integrations import economic_backend_r7c as api
from anc.integrations.economic_pocket_p2 import parse_snapshot
from validation.economic_mesh_p3 import fixture, SEEDS
from validation.rust_relational_r4b import family, reference

def encode(data):
    return json.dumps(data).encode("ascii")

class BackendTests(unittest.TestCase):
    def setUp(self):
        self.wire,self.ctx=fixture(369,scoped=9,count=9)
    def test_explicit_selection(self):
        for invalid in ("auto","native",None,True):
            with self.assertRaises(ValueError):
                api.analyze_snapshot(self.wire,context=self.ctx,backend=invalid)
        with self.assertRaises(TypeError):
            api.analyze_snapshot(self.wire,context=self.ctx)
    def test_python_without_native_import(self):
        with patch.object(api.importlib,"import_module",side_effect=AssertionError("unexpected native import")):
            self.assertEqual(len(api.analyze_snapshot(self.wire,context=self.ctx,backend="python")["prefixes"]),820)
            api.analyze_relations(self.wire,context=self.ctx,backend="python")
    def test_missing_native_no_fallback(self):
        with patch.object(api.importlib,"import_module",side_effect=ImportError("missing")), \
             patch.object(api,"_python_mesh",side_effect=AssertionError("fallback")), \
             patch.object(api,"_python_relations",side_effect=AssertionError("fallback")):
            with self.assertRaises(api.NativeUnavailable):
                api.analyze_snapshot(self.wire,context=self.ctx,backend="rust")
            with self.assertRaises(api.NativeUnavailable):
                api.analyze_relations(self.wire,context=self.ctx,backend="rust")
    def test_incompatible_native(self):
        with patch.object(api.importlib,"import_module",return_value=object()):
            with self.assertRaises(api.NativeUnavailable):
                api.analyze_snapshot(self.wire,context=self.ctx,backend="rust")
    def test_native_failure_no_fallback(self):
        with patch.object(api,"_native",return_value=lambda *args: (_ for _ in ()).throw(ValueError("native rejected"))), \
             patch.object(api,"_python_mesh",side_effect=AssertionError("fallback")), \
             patch.object(api,"_python_relations",side_effect=AssertionError("fallback")):
            with self.assertRaisesRegex(ValueError,"native rejected"):
                api.analyze_snapshot(self.wire,context=self.ctx,backend="rust")
            with self.assertRaisesRegex(ValueError,"native rejected"):
                api.analyze_relations(self.wire,context=self.ctx,backend="rust")
    def test_bad_native_flags(self):
        for raw in ("{}",'{"authority_granted":true,"evidence_verified":false,"real_funds":false}'):
            with patch.object(api,"_native",return_value=lambda *args:raw):
                with self.assertRaises(RuntimeError):
                    api.analyze_snapshot(self.wire,context=self.ctx,backend="rust")
    def test_query_and_context_bounds(self):
        a,b,c=self.ctx.pockets[:3]
        for backend in ("python","rust"):
            for triples in ([(a,b,c)],((a,a,c),),((a,b,"root/0/1/1"),),((a,b,c),)*28):
                with self.assertRaises(ValueError):
                    api.analyze_relations(self.wire,context=self.ctx,triples=triples,backend=backend)
            with self.assertRaises(ValueError):
                api.analyze_snapshot(self.wire,context=replace(self.ctx,pockets=()),backend=backend)
            with self.assertRaises(ValueError):
                api.analyze_snapshot(bytearray(self.wire),context=self.ctx,backend=backend)

def run():
    rows=[]
    for seed in SEEDS:
        for scoped,count in ((9,9),(81,369),(729,4096)):
            wire,ctx=fixture(seed,scoped=scoped,count=count)
            if count==4096:
                data=json.loads(wire)
                for event in data["events"]:event["amount_atomic"]=str(2**256-1)
                wire=encode(data)
            triples=tuple(itertools.islice(itertools.permutations(ctx.pockets[:6],3),27))
            py=api.analyze_snapshot(wire,context=ctx,backend="python")
            rs=api.analyze_snapshot(wire,context=ctx,backend="rust")
            assert py==rs and len(py["prefixes"])==820
            rel=api.analyze_relations(wire,context=ctx,triples=triples,backend="python")
            native=api.analyze_relations(wire,context=ctx,triples=triples,backend="rust")
            assert rel==native
            # The independent exhaustive oracle is used for bounded small/sparse fixtures.
            if count!=4096:
                snap=parse_snapshot(wire,context=ctx)
                expected=reference(snap.to_payload(),triples)
                assert all(rel[k]==v for k,v in expected.items())
            assert py["digest"]==rel["snapshot_digest"]
            rows.append(dict(seed=seed,scoped=scoped,events=count,digest=py["digest"]))
    for edges in ([(0,1),(1,2),(2,0)],[(0,1),(1,0)],[]):
        data,ctx,triples=family(edges)
        wire=encode(data);triples=tuple(triples)
        actual=api.analyze_relations(wire,context=ctx,triples=triples,backend="python")
        native=api.analyze_relations(wire,context=ctx,triples=triples,backend="rust")
        assert actual==native
        expected=reference(data,triples)
        assert all(actual[k]==v for k,v in expected.items())
    w,c=fixture(369,scoped=9,count=9)
    for backend in ("python","rust"):
        for bad in (b"{}",w+b" {}",w.replace(b'{',b'{"schema":"bad",',1)):
            for fn in (api.analyze_snapshot,api.analyze_relations):
                try:fn(bad,context=c,backend=backend)
                except ValueError:pass
                else:raise AssertionError("bad snapshot accepted")
    # Non-gating end-to-end timing. Both return the same full report; no memory,
    # speedup threshold or cross-machine inference. Alternate order.
    timings=[]
    for scoped,count in ((9,9),(81,369),(729,4096)):
        w,c=fixture(936,scoped=scoped,count=count)
        samples={"python":[],"rust":[]}
        for backend in samples:api.analyze_snapshot(w,context=c,backend=backend)
        for i in range(6):
            for backend in (("python","rust") if i%2==0 else ("rust","python")):
                start=time.perf_counter_ns()
                api.analyze_snapshot(w,context=c,backend=backend)
                samples[backend].append(time.perf_counter_ns()-start)
        timings.append(dict(scoped=scoped,events=count,samples_ns=samples,
            median_ns={k:statistics.median(v) for k,v in samples.items()}))
    return dict(schema="phi369.anc.backend.r7c.v1",paired_snapshots=rows,
        additional_relational_families=3,malformed_snapshot_checks=12,
        timings=timings,authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reference-only",action="store_true")
    args=p.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BackendTests))
    if not result.wasSuccessful():raise SystemExit(1)
    if not args.reference_only:print(json.dumps(run(),sort_keys=True,indent=2))
