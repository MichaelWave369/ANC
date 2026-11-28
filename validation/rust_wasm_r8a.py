"""Independent Python fixtures for the actual generated WebAssembly module."""
from __future__ import annotations
import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from anc.integrations.economic_backend_r7c import analyze_snapshot,analyze_relations
from validation.economic_mesh_p3 import fixture,SEEDS
from validation.rust_relational_r4b import family,reference
from anc.integrations.economic_pocket_p2 import parse_snapshot

def encode(x):return json.dumps(x,separators=(",",":")).encode("ascii")
def run(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    def add(name,w,c,triples):
        triples=tuple(triples)
        mesh=analyze_snapshot(w,context=c,backend="python")
        rel=analyze_relations(w,context=c,triples=triples,backend="python")
        if len(rel["junctions"])<100:
            independent=reference(parse_snapshot(w,context=c).to_payload(),triples)
            assert all(rel[k]==v for k,v in independent.items())
        files=dict(wire=name+".wire.json",context=name+".context.json",queries=name+".queries.txt",
                   mesh=name+".mesh.json",relations=name+".relations.json")
        for kind,data in (("wire",w),("context",encode(asdict(c))),
            ("queries","\n".join(",".join(t) for t in triples).encode("ascii")),
            ("mesh",encode(mesh)),("relations",encode(rel))):
            (out/files[kind]).write_bytes(data)
        rows.append(dict(name=name,**files))
    for seed in SEEDS:
        w,c=fixture(seed);add("sparse-"+str(seed),w,c,itertools.islice(itertools.permutations(c.pockets[:6],3),27))
    w,c=fixture(369,scoped=729,count=4096);d=json.loads(w)
    for e in d["events"]:e["amount_atomic"]=str(2**256-1)
    add("maximum",encode(d),c,())
    for name,edges in (("triangle",[(0,1),(1,2),(2,0)]),("reciprocal",[(0,1),(1,0)]),("empty",[])):
        d,c,t=family(edges);add(name,encode(d),c,t)
    (out/"manifest.json").write_bytes(encode(rows))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
