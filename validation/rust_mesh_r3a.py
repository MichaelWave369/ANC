"""Run Rust typed fixture adapter against independent P2/P3 reference.

The adapter does not accept raw JSON. Python serializes restricted fixture
fields without calling the P2 validator first, then separately validates the
JSON for the reference result. Hashing both canonical outputs uses Python's
hashlib, not a native SHA-256 implementation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

from anc.integrations.economic_pocket_p2 import parse_snapshot
from anc.integrations.economic_mesh_p3 import build_mesh
from validation.economic_mesh_p3 import fixture, PREFIXES, flat_query, SEEDS

DOMAIN=b"phi369.anc.economic-pocket.snapshot.v1\x00"
FLOW_KEYS=("events","known_amount_events","unknown_amount_events","known_amount_sum",
           "reported_delivered","reported_not_delivered","unknown_delivery")


def encode(data, context):
    def field(x):
        if x is None: return "null"
        if type(x) not in (str,int): raise ValueError("fixture field must be string/int/null")
        s=str(x)
        if not s.isascii() or any(ch in s for ch in "\t\r\n"):
            raise ValueError("fixture field outside adapter alphabet")
        return s
    rows=[("P2",context.window_start,context.window_end,context.as_of,
           data["window_start"],data["window_end"],data["as_of"])]
    rows.extend(("S",p) for p in context.pockets)
    rows.extend(("V",c["pocket"],c["state"]) for c in data["coverage"])
    rows.extend(("E",*(e[k] for k in ("event_id","payer","payee","occurred_at","observed_at",
                   "amount_atomic","delivery","source_ref","source_digest"))) for e in data["events"])
    return ("\n".join("\t".join(map(field,row)) for row in rows)+"\n").encode("ascii")


def invoke(binary,data,ctx):
    return subprocess.run([str(binary.resolve())],input=encode(data,ctx),
                          capture_output=True,timeout=30,check=False)


def accepted(binary,data,ctx,*,oracle=False):
    wire=json.dumps(data).encode()
    snapshot=parse_snapshot(wire,context=ctx)
    mesh=build_mesh(wire,context=ctx)
    result=invoke(binary,data,ctx)
    if result.returncode!=0: raise AssertionError(result.stderr.decode(errors="replace"))
    lines=result.stdout.decode("ascii").splitlines()
    if len(lines)!=823 or lines[0]!="OK":
        raise AssertionError("invalid native output")
    canonical=lines[1].encode("ascii")
    if canonical!=snapshot.canonical_json:
        raise AssertionError("canonical bytes mismatch")
    digest=hashlib.sha256(DOMAIN+canonical).hexdigest()
    if digest!=snapshot.snapshot_digest:
        raise AssertionError("digest mismatch")
    if tuple(map(int,lines[2].split("\t"))) != (len(mesh.nodes),mesh.coverage_visits,mesh.event_visits):
        raise AssertionError("work count mismatch")
    seen=set()
    for line in lines[3:]:
        p,*cols=line.split("\t")
        if p not in PREFIXES or p in seen or len(cols)!=27:
            raise AssertionError("bad or repeated prefix output")
        seen.add(p)
        a=mesh.query(p)
        if oracle and a!=flat_query(data,p):
            raise AssertionError("flat oracle mismatch "+p)
        expected=[a.capacity,a.reported_partial_leaves,a.unknown_leaves,a.unscoped_leaves]
        for f in (a.internal,a.incoming,a.outgoing):
            expected.extend(getattr(f,k) for k in FLOW_KEYS)
        expected.extend((a.known_reported_net,"false"))
        if cols!=list(map(str,expected)):
            raise AssertionError("native aggregate mismatch "+p)
    if seen!=set(PREFIXES): raise AssertionError("prefix coverage mismatch")
    return dict(snapshot_digest=digest,prefixes=len(seen),allocated_nodes=len(mesh.nodes))


def rejected(binary,data,ctx):
    try:
        parse_snapshot(json.dumps(data).encode(),context=ctx)
    except ValueError:
        pass
    else:
        raise AssertionError("Python accepted negative fixture")
    result=invoke(binary,data,ctx)
    if result.returncode!=2 or result.stdout or not result.stderr.startswith(b"REJECT:"):
        raise AssertionError("Rust did not cleanly reject negative fixture")


def run(binary):
    runs=[]
    for seed in SEEDS:
        wire,ctx=fixture(seed)
        data=json.loads(wire)
        runs.append(dict(seed=seed,**accepted(binary,data,ctx,oracle=True)))
    wire,ctx=fixture(369,scoped=729,count=4096)
    data=json.loads(wire)
    for e in data["events"]: e["amount_atomic"]=str(2**256-1)
    maximum=accepted(binary,data,ctx)
    data["coverage"].reverse()
    data["events"].reverse()
    if accepted(binary,data,ctx)!=maximum: raise AssertionError("ordering changed result")
    wire,ctx=fixture(936,scoped=9,count=9)
    base=json.loads(wire)
    empty=copy.deepcopy(base)
    empty["events"]=[]
    for c in empty["coverage"]: c["state"]="unknown"
    empty_result=accepted(binary,empty,ctx,oracle=True)
    negatives=[]
    for name,changes in (
        ("zero",{"amount_atomic":"0"}),("leading_zero",{"amount_atomic":"01"}),
        ("uint256_overflow",{"amount_atomic":str(2**256)}),
        ("out_of_scope",{"payee":"root/0/1/1"}),("self_transfer",{"payee":base["events"][0]["payer"]}),
        ("future_observation",{"observed_at":211}),("outside_window",{"occurred_at":200}),
        ("bad_digest",{"source_digest":"x"*64}),("bad_id",{"event_id":"bad/id"}),
        ("bad_delivery",{"delivery":"verified"})):
        data=copy.deepcopy(base);data["events"][0].update(changes)
        rejected(binary,data,ctx);negatives.append(name)
    data=copy.deepcopy(base);data["events"].append(data["events"][0])
    rejected(binary,data,ctx);negatives.append("duplicate_event")
    data=copy.deepcopy(base);data["coverage"].pop()
    rejected(binary,data,ctx);negatives.append("missing_coverage")
    data=copy.deepcopy(base);data["coverage"][0]["state"]="complete"
    rejected(binary,data,ctx);negatives.append("invalid_coverage")
    rejected(binary,base,replace(ctx,as_of=211));negatives.append("context_mismatch")
    return dict(schema="phi369.anc.rust-native.r3a.v1",seeded=runs,maximum=maximum,
                empty=empty_result,rejection_cases=negatives,canonical_bytes_match=True,
                hash_implementation="Python hashlib on both independently emitted byte streams",
                native_json_ingestion=False,authority_granted=False,real_funds=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--binary",required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.binary),sort_keys=True,indent=2))
