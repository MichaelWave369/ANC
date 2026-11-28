"""R7a: exercise the installed extension directly against Python P2/P3."""
from __future__ import annotations
import copy
import importlib
import inspect
import json
from dataclasses import asdict,replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import _anc_native as native
from anc.integrations.economic_pocket_p2 import parse_snapshot,MAX_WIRE
from anc.integrations.economic_mesh_p3 import build_mesh
from validation.economic_mesh_p3 import fixture,PREFIXES,SEEDS

def encode(x):
    return json.dumps(x).encode("ascii")

def context(ctx):
    return encode(asdict(ctx))

def check(wire,ctx):
    snap=parse_snapshot(wire,context=ctx)
    mesh=build_mesh(wire,context=ctx)
    v=json.loads(native.analyze_snapshot(wire,context(ctx)))
    assert v["canonical"].encode("ascii")==snap.canonical_json
    assert v["digest"]==snap.snapshot_digest==mesh.snapshot_digest
    assert (v["allocated_nodes"],v["coverage_visits"],v["event_visits"])==(len(mesh.nodes),mesh.coverage_visits,mesh.event_visits)
    assert all(v[k] is False for k in ("authority_granted","evidence_verified","real_funds"))
    assert set(v["prefixes"])==set(PREFIXES)
    for p in PREFIXES:
        a=mesh.query(p);expected=asdict(a)
        for d in ("internal","incoming","outgoing"):
            expected[d]["known_amount_sum"]=str(expected[d]["known_amount_sum"])
        expected.update(known_reported_net=str(a.known_reported_net),complete=False)
        assert v["prefixes"][p]==expected,p
    return v["digest"]

def run():
    assert native.API_VERSION=="phi369.anc.python.r7a.v1"
    # No hidden Python implementation or subprocess fallback.
    extension=native if Path(native.__file__).suffix in (".pyd",".so") else importlib.import_module("_anc_native._anc_native")
    assert Path(extension.__file__).suffix in (".pyd",".so"),extension.__file__
    assert inspect.isbuiltin(native.analyze_snapshot)
    assert native.analyze_snapshot is extension.analyze_snapshot
    accepted=[];rejected=[]
    def positive(name,w,c):
        accepted.append(dict(case=name,digest=check(w,c)))
    def negative(name,w,c,exc=ValueError):
        try:native.analyze_snapshot(w,c)
        except exc:rejected.append(name)
        else:raise AssertionError("accepted "+name)
    for seed in SEEDS:
        w,c=fixture(seed);positive(str(seed),w,c)
    w,c=fixture(369,scoped=729,count=4096)
    data=json.loads(w)
    for e in data["events"]:e["amount_atomic"]=str(2**256-1)
    positive("maximum_uint256",encode(data),c)
    data["coverage"].reverse();data["events"].reverse()
    positive("reordered",encode(data),c)
    assert accepted[-1]["digest"]==accepted[-2]["digest"]
    w,c=fixture(936,scoped=9,count=9);base=json.loads(w);cb=context(c)
    positive("escaped_ascii",w.replace(b'"schema"',b'"\\u0073chema"').replace(b'root/',b'root\\u002f'),c)
    empty=copy.deepcopy(base);empty["events"]=[]
    for x in empty["coverage"]:x["state"]="unknown"
    positive("unknown_empty",encode(empty),c)
    for name,raw in (
        ("duplicate_root",w.replace(b'{',b'{"schema":"bad",',1)),
        ("duplicate_escaped",w.replace(b'"schema":',b'"\\u0073chema":"bad","schema":',1)),
        ("duplicate_nested",w.replace(b'"event_id":',b'"event_id":"other","event_id":',1)),
        ("invalid_utf8",b'\xff'),("oversized",b' '*(MAX_WIRE+1)),
        ("empty",b""),("trailing",w+b" {}"),("wrong_root",b"[]"),
        ("wrong_cutoff",encode({**base,"as_of":211})),
        ("bool_cutoff",encode({**base,"as_of":True})),
        ("unknown_field",encode({**base,"authority_granted":True})),
    ):negative(name,raw,cb)
    for key,value in (("amount_atomic",str(2**256)),("amount_atomic","0"),
                      ("source_digest","x"*64),("observed_at",211),("delivery","verified")):
        x=copy.deepcopy(base);x["events"][0][key]=value
        negative(f"{key}:{value}",encode(x),cb)
    negative("context_mismatch",w,context(replace(c,as_of=211)))
    negative("context_duplicate",w,cb.replace(b'{',b'{"window_start":100,',1))
    negative("context_oversized",w,b" "*32769)
    negative("context_empty",w,b"")
    negative("text_wire",w.decode(),cb,TypeError)
    negative("bytearray_wire",bytearray(w),cb,TypeError)
    negative("text_context",w,cb.decode(),TypeError)
    # Independent calls, deterministic results, no shared mutable state.
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(lambda _:native.analyze_snapshot(w,cb),range(3)))
    assert results[0]==results[1]==results[2]
    assert check(w,c)==json.loads(results[0])["digest"]
    return dict(schema=native.API_VERSION,accepted=accepted,rejected=rejected,
        concurrent_calls=3,authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,indent=2))
