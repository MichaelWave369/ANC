"""Independent relational oracle: union-find, bitset transitive closure,
and exhaustive temporal triples on bounded synthetic query fixtures.
No inference of intent, completeness, identity, or settlement.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from anc.integrations.economic_pocket_p2 import SCHEMA, SnapshotContext, parse_snapshot
from validation.economic_mesh_p3 import fixture, SEEDS, LEAVES


def reference(data, triples):
    nodes=sorted(c["pocket"] for c in data["coverage"])
    index={n:i for i,n in enumerate(nodes)}
    n=len(nodes)
    parent=list(range(n))
    def find(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    reach=[1<<i for i in range(n)]
    junctions={}
    for e in data["events"]:
        a,b=e["payer"],e["payee"]
        i,j=index[a],index[b]
        parent[find(i)]=find(j)
        reach[i]|=1<<j
        row=junctions.setdefault((a,b),dict(payer=a,payee=b,reports=0,
                            unknown_amounts=0,known_sum=0,times=[]))
        row["reports"]+=1
        row["times"].append(e["occurred_at"])
        if e["amount_atomic"] is None:row["unknown_amounts"]+=1
        else:row["known_sum"]+=int(e["amount_atomic"])
    for k in range(n):
        bit=1<<k
        for i in range(n):
            if reach[i]&bit:reach[i]|=reach[k]
    weak={}
    for i in range(n):
        p=find(i);weak[p]=weak.get(p,0)+1
    remaining=set(range(n))
    strong=[]
    while remaining:
        i=min(remaining)
        group={j for j in remaining if (reach[i]>>j)&1 and (reach[j]>>i)&1}
        strong.append(len(group));remaining-=group
    structure=dict(scoped_vertices=n,
        unknown_vertices=sum(c["state"]=="unknown" for c in data["coverage"]),
        directed_edges=len(junctions),reports=len(data["events"]),
        reciprocal_pairs=sum(a<b and (b,a) in junctions for a,b in junctions),
        weak_component_sizes=sorted(weak.values()),strong_component_sizes=sorted(strong),
        vertices_in_directed_cycles=sum(x for x in strong if x>1))
    for j in junctions.values():
        j["known_sum"]=str(j["known_sum"]);j["times"].sort()
    witnesses=[]
    for a,b,c in triples:
        # Exhaustive enumeration is independent of Rust's greedy search.
        times=[junctions.get(edge,{}).get("times",[]) for edge in ((a,b),(b,c),(c,a))]
        if len(times[0])*len(times[1])*len(times[2])>1_000_000:
            raise ValueError("oracle query exceeds fixture product budget")
        result=min((t for t in itertools.product(*times) if t[0]<t[1]<t[2]),default=None)
        witnesses.append(dict(triple=[a,b,c],times=list(result) if result else None))
    return dict(structure=structure,junctions=[junctions[k] for k in sorted(junctions)],witnesses=witnesses)


def invoke(binary,wire,ctx,triples):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"context.json"
        p.write_text(json.dumps(asdict(ctx)),encoding="utf-8")
        return subprocess.run([str(binary.resolve()),str(p),*(",".join(t) for t in triples)],
                              input=wire,capture_output=True,timeout=30,check=False)


def compare(binary,data,ctx,triples):
    wire=json.dumps(data).encode()
    snapshot=parse_snapshot(wire,context=ctx)
    expected=reference(snapshot.to_payload(),triples)
    r=invoke(binary,wire,ctx,triples)
    if r.returncode!=0:raise AssertionError(r.stderr.decode(errors="replace"))
    actual=json.loads(r.stdout)
    expected.update(schema="phi369.anc.relational.r4b.v1",snapshot_digest=snapshot.snapshot_digest,
                    authority_granted=False,evidence_verified=False,real_funds=False)
    if actual!=expected:raise AssertionError("relational parity mismatch")
    return actual


def family(edges, *, relabel=None, reverse=False):
    nodes=list(LEAVES[:9])
    if relabel is not None:nodes=[nodes[i] for i in relabel]
    events=[]
    for i,(a,b) in enumerate(edges):
        t=100+(len(edges)-1-i if reverse else i)
        events.append(dict(event_id=f"e-{i}",payer=nodes[a],payee=nodes[b],occurred_at=t,
                           observed_at=t+1,amount_atomic=None if i%5==0 else "369",
                           delivery=("unknown","reported_delivered","reported_not_delivered")[i%3],
                           source_ref="fixture",source_digest="a"*64))
    data=dict(schema=SCHEMA,window_start=100,window_end=200,as_of=210,
        coverage=[dict(pocket=p,state="unknown" if i>=6 else "reported_partial") for i,p in enumerate(nodes)],
        events=events)
    ctx=SnapshotContext(100,200,210,tuple(nodes))
    triples=[tuple(nodes[i] for i in t) for t in itertools.permutations(range(3))]
    return data,ctx,triples


def run(binary):
    rows=[]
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
        d,c,t=family(edges)
        baseline=compare(binary,d,c,t)
        rows.append(dict(case=name,digest=baseline["snapshot_digest"],structure=baseline["structure"]))
        for seed in SEEDS:
            indices=list(range(9));random.Random(seed).shuffle(indices)
            d,c,t=family(edges,relabel=indices)
            relabeled=compare(binary,d,c,t)
            assert relabeled["structure"]==baseline["structure"]
            assert [w["times"] for w in relabeled["witnesses"]]==[w["times"] for w in baseline["witnesses"]]
            rows.append(dict(case=f"{name}-relabel-{seed}",digest=relabeled["snapshot_digest"],
                             structure=relabeled["structure"]))
    d,c,t=family(families["two_triangles"])
    fwd=compare(binary,d,c,t)
    d,c,t=family(families["two_triangles"],reverse=True)
    rev=compare(binary,d,c,t)
    assert fwd["structure"]==rev["structure"] and fwd["witnesses"]!=rev["witnesses"]
    rows.append(dict(case="reverse_time",digest=rev["snapshot_digest"],structure=rev["structure"]))
    d,c,t=family(families["two_triangles"])
    for e in d["events"]:e["occurred_at"]=101;e["observed_at"]=102
    tied=compare(binary,d,c,t)
    assert all(w["times"] is None for w in tied["witnesses"])
    rows.append(dict(case="equal_time",digest=tied["snapshot_digest"],structure=tied["structure"]))
    for seed in SEEDS:
        wire,c=fixture(seed);d=json.loads(wire)
        t=list(itertools.islice(itertools.permutations(c.pockets[:6],3),27))
        result=compare(binary,d,c,t)
        rows.append(dict(case=f"sparse-{seed}",digest=result["snapshot_digest"],structure=result["structure"]))
    wire,c=fixture(369,scoped=729,count=4096);d=json.loads(wire)
    for e in d["events"]:e["amount_atomic"]=str(2**256-1)
    result=compare(binary,d,c,[])
    rows.append(dict(case="maximum_scope",digest=result["snapshot_digest"],structure=result["structure"]))
    # Reject bad snapshots and invalid query separately; no partial output.
    bad=copy.deepcopy(d);bad["events"][0]["observed_at"]=211
    try:parse_snapshot(json.dumps(bad).encode(),context=c)
    except ValueError:pass
    else:raise AssertionError("invalid fixture accepted by Python")
    r=invoke(binary,json.dumps(bad).encode(),c,[])
    assert r.returncode==2 and not r.stdout
    r=invoke(binary,wire,c,[(c.pockets[0],)*3])
    assert r.returncode==2 and not r.stdout
    return dict(schema="phi369.anc.relational.r4b.report.v1",cases=rows,
                comparisons=len(rows),rejection_cases=2,authority_granted=False,real_funds=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
