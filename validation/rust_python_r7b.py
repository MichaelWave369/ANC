"""Installed native relational binding compared to the independent R4b oracle."""
from __future__ import annotations
import copy
import inspect
import itertools
import json
import random
from dataclasses import asdict
import _anc_native as native
from anc.integrations.economic_pocket_p2 import parse_snapshot
from validation.economic_mesh_p3 import fixture,SEEDS
from validation.rust_relational_r4b import reference,family

def encode(v):return json.dumps(v).encode("ascii")
def queries(ts):return "\n".join(",".join(t) for t in ts).encode("ascii")

def check(data,ctx,triples):
    wire=encode(data);snap=parse_snapshot(wire,context=ctx)
    expected=reference(snap.to_payload(),triples)
    expected.update(schema="phi369.anc.relational.r4b.v1",snapshot_digest=snap.snapshot_digest,
        authority_granted=False,evidence_verified=False,real_funds=False)
    result=json.loads(native.analyze_relations(wire,encode(asdict(ctx)),queries(triples)))
    assert result==expected,"relational parity mismatch"
    return result

def run():
    assert native.RELATIONAL_API_VERSION=="phi369.anc.python.r7b.v1"
    assert inspect.isbuiltin(native.analyze_relations)
    rows=[];rejected=[]
    def record(name,d,c,t):
        result=check(d,c,t);rows.append(dict(case=name,digest=result["snapshot_digest"],structure=result["structure"]))
        return result
    families={
        "ring":[(i,(i+1)%6) for i in range(6)],
        "two_triangles":[(0,1),(1,2),(2,0),(3,4),(4,5),(5,3)],
        "chain":[(i,i+1) for i in range(5)],
        "hub":[(0,i) for i in range(1,6)],
        "reciprocal":[(0,1),(1,0),(2,3),(3,2),(4,5),(5,4)],
        "empty":[],
        "repeated":[(0,1),(1,2),(2,0),(0,1),(1,2),(2,0),(2,1)],
    }
    for name,edges in families.items():
        d,c,t=family(edges);base=record(name,d,c,t)
        for seed in SEEDS:
            ix=list(range(9));random.Random(seed).shuffle(ix)
            d,c,t=family(edges,relabel=ix);v=record(f"{name}-relabel-{seed}",d,c,t)
            assert v["structure"]==base["structure"]
            assert [x["times"] for x in v["witnesses"]]==[x["times"] for x in base["witnesses"]]
    d,c,t=family(families["two_triangles"],reverse=True);record("reverse_time",d,c,t)
    d,c,t=family(families["two_triangles"])
    for e in d["events"]:e["occurred_at"]=101;e["observed_at"]=102
    assert all(x["times"] is None for x in record("equal_time",d,c,t)["witnesses"])
    for seed in SEEDS:
        w,c=fixture(seed);d=json.loads(w);t=list(itertools.islice(itertools.permutations(c.pockets[:6],3),27))
        record(f"sparse-{seed}",d,c,t)
    w,c=fixture(369,scoped=729,count=4096);d=json.loads(w)
    for e in d["events"]:e["amount_atomic"]=str(2**256-1)
    record("maximum_scope",d,c,[])
    d,c,t=family(families["two_triangles"]);w=encode(d);cb=encode(asdict(c));q=queries(t[:1])
    def reject(name,w=w,cb=cb,q=q,exc=ValueError):
        try:native.analyze_relations(w,cb,q)
        except exc:rejected.append(name)
        else:raise AssertionError("unexpected acceptance: "+name)
    reject("unscoped",q=queries([(c.pockets[0],c.pockets[1],"root/9/9/9")]))
    reject("repeated_leaf",q=queries([(c.pockets[0],)*3]))
    reject("too_many",q=b"\n".join([q]*28))
    reject("trailing_newline",q=q+b"\n")
    reject("bad_separator",q=q.replace(b",",b";"))
    reject("invalid_path",q=q.replace(b"root/",b"ROOT/"))
    reject("non_ascii",q=b"\xff")
    reject("invalid_snapshot",w=b"{}")
    reject("invalid_context",cb=b"{}")
    reject("query_text",q=q.decode(),exc=TypeError)
    return dict(schema=native.RELATIONAL_API_VERSION,cases=rows,comparisons=len(rows),
        rejections=rejected,authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":print(json.dumps(run(),sort_keys=True,indent=2))
