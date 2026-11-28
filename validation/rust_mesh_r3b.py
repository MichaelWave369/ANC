"""Raw P2 wire differential tests, independent native SHA-256."""
from __future__ import annotations
import argparse
import copy
import json
import subprocess
import tempfile
from pathlib import Path
from dataclasses import asdict, replace
from anc.integrations.economic_pocket_p2 import parse_snapshot, MAX_WIRE
from anc.integrations.economic_mesh_p3 import build_mesh
from validation.economic_mesh_p3 import fixture, PREFIXES, SEEDS

def invoke(binary, wire, ctx):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"context.json"
        path.write_text(json.dumps(asdict(ctx)),encoding="utf-8")
        return subprocess.run([str(binary.resolve()),str(path)],input=wire,
                              capture_output=True,timeout=30,check=False)

def encode(data):
    return json.dumps(data).encode()

def positive(binary,wire,ctx):
    snap=parse_snapshot(wire,context=ctx)
    mesh=build_mesh(wire,context=ctx)
    r=invoke(binary,wire,ctx)
    if r.returncode!=0: raise AssertionError(r.stderr.decode(errors="replace"))
    v=json.loads(r.stdout)
    assert v["canonical"].encode("ascii")==snap.canonical_json
    assert v["digest"]==snap.snapshot_digest==mesh.snapshot_digest
    assert (v["allocated_nodes"],v["coverage_visits"],v["event_visits"])==(len(mesh.nodes),mesh.coverage_visits,mesh.event_visits)
    assert all(v[k] is False for k in ("authority_granted","evidence_verified","real_funds"))
    assert set(v["prefixes"])==set(PREFIXES)
    for p in PREFIXES:
        a=mesh.query(p)
        expected=asdict(a)
        for d in ("internal","incoming","outgoing"):
            expected[d]["known_amount_sum"]=str(expected[d]["known_amount_sum"])
        expected.update(known_reported_net=str(a.known_reported_net),complete=False)
        assert v["prefixes"][p]==expected,p
    return snap.snapshot_digest

def negative(binary,wire,ctx):
    try:
        parse_snapshot(wire,context=ctx)
    except ValueError:
        pass
    else:
        raise AssertionError("Python accepted negative fixture")
    r=invoke(binary,wire,ctx)
    assert r.returncode==2 and not r.stdout and r.stderr.startswith(b"REJECT:"),r.stderr

def run(binary):
    accepted=[]
    for seed in SEEDS:
        wire,ctx=fixture(seed)
        accepted.append({"case":str(seed),"digest":positive(binary,wire,ctx)})
    wire,ctx=fixture(369,scoped=729,count=4096)
    data=json.loads(wire)
    for e in data["events"]:e["amount_atomic"]=str(2**256-1)
    digest=positive(binary,encode(data),ctx)
    data["coverage"].reverse();data["events"].reverse()
    assert positive(binary,encode(data),ctx)==digest
    accepted.append({"case":"maximum_and_reordered","digest":digest})
    wire,ctx=fixture(936,scoped=9,count=9)
    base=json.loads(wire)
    # Escaped ASCII keys and values must normalize identically.
    escaped=wire.replace(b'"schema"',b'"\\u0073chema"').replace(b'root/',b'root\\u002f')
    assert positive(binary,escaped,ctx)==positive(binary,wire,ctx)
    accepted.append({"case":"escaped_ascii","digest":positive(binary,escaped,ctx)})
    unknown=copy.deepcopy(base);unknown["events"]=[]
    for c in unknown["coverage"]:c["state"]="unknown"
    accepted.append({"case":"unknown_empty","digest":positive(binary,encode(unknown),ctx)})
    cases={
        "duplicate_root":wire.replace(b'{',b'{"schema":"bad",',1),
        "duplicate_escaped":wire.replace(b'"schema":',b'"\\u0073chema":"bad","schema":',1),
        "duplicate_nested":wire.replace(b'"event_id":',b'"event_id":"other","event_id":',1),
        "trailing":wire+b' {}',"invalid_utf8":b'\xff',"oversized":b' '*(MAX_WIRE+1),
        "nonfinite":wire.replace(b'"window_start": 100',b'"window_start": NaN'),
        "array_root":b'[]',"unknown_root_field":encode({**base,"authority_granted":True}),
        "bool_time":encode({**base,"as_of":True}),
        "float_time":encode({**base,"as_of":210.0}),
        "wrong_window":encode({**base,"as_of":211}),
    }
    for key,value in (("amount_atomic",0),("amount_atomic","0"),("amount_atomic",str(2**256)),
                      ("source_digest","x"*64),("delivery","verified"),("observed_at",211),
                      ("payee","root/0/1/1"),("source_ref","bad/ref"),("amount_atomic",True)):
        x=copy.deepcopy(base);x["events"][0][key]=value
        cases[f"{key}:{value}"]=encode(x)
    for key in ("amount_atomic","event_id"):
        x=copy.deepcopy(base);del x["events"][0][key];cases["missing_"+key]=encode(x)
    x=copy.deepcopy(base);x["events"].append(x["events"][0]);cases["duplicate_event"]=encode(x)
    x=copy.deepcopy(base);x["events"][0]["risk_label"]=True;cases["event_extension"]=encode(x)
    x=copy.deepcopy(base);x["coverage"].pop();cases["missing_coverage"]=encode(x)
    for name,raw in cases.items():
        try:negative(binary,raw,ctx)
        except AssertionError as e:raise AssertionError(name) from e
    negative(binary,wire,replace(ctx,as_of=211))
    # Python's int parser accepts lexical -0; serde_json may represent it
    # as a float. Explicitly measure rather than asserting universal parity.
    zero=copy.deepcopy(base);zero["window_start"]=0
    zero_ctx=replace(ctx,window_start=0)
    raw=encode(zero).replace(b'"window_start": 0',b'"window_start": -0')
    parse_snapshot(raw,context=zero_ctx)
    r=invoke(binary,raw,zero_ctx)
    if r.returncode==0:positive(binary,raw,zero_ctx);zero_result="equal"
    elif r.returncode==2 and not r.stdout:zero_result="native_stricter"
    else:raise AssertionError("unexpected negative-zero response")
    return {"schema":"phi369.anc.rust-native.r3b.v1","accepted":accepted,
        "rejections":list(cases)+["independent_context_mismatch"],"negative_zero":zero_result,
        "authority_granted":False,"real_funds":False,"native_sha256":True}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
