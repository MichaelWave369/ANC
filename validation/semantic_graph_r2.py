"""R2: validate a bounded, normalized public MuseHub graph observation.

The input is observed external metadata, not an authenticated scanner export.
No code execution, remote calls, authorization, or complete recall claim.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import re
from validation.semantic_context_r1 import inventory, measure, PIN

URL = "https://musehub.ai/s/RxC3zmpg2rOzhkfV"
MAX_BYTES = 256 * 1024
MAX_NODES = 600
MAX_EDGES = 3600
PATH = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.py", re.ASCII)
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", re.ASCII)

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")

def load(raw):
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_BYTES:
        raise ValueError("graph receipt byte bound")
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError("duplicate JSON key")
            d[k]=v
        return d
    def reject(_):
        raise ValueError("nonfinite JSON")
    return json.loads(raw,object_pairs_hook=unique,parse_constant=reject)

def exact(v,keys):
    if type(v) is not dict or set(v)!=set(keys.split()):
        raise ValueError("unexpected object fields")

def bounded_int(v,lo,hi):
    if type(v) is not int or not lo<=v<=hi:
        raise ValueError("invalid integer")
    return v

def validate(v):
    exact(v,"schema source_url source_commit reported_commits graph")
    if v["schema"]!="phi369.anc.muse-graph-observation.r2.v1" or v["source_url"]!=URL or v["source_commit"] is not None:
        raise ValueError("unsupported observation or invented source pin")
    bounded_int(v["reported_commits"],1,1000000)
    g=v["graph"]
    exact(g,"focus depth counts limits truncated unresolved nodes edges")
    depth=bounded_int(g["depth"],1,3)
    exact(g["limits"],"nodes")
    ceiling=bounded_int(g["limits"]["nodes"],1,MAX_NODES)
    # R2 supports this observed complete-looking bounded representation only.
    # A truncated/nonempty unresolved trace needs a separately designed contract.
    if g["truncated"] is not False or type(g["unresolved"]) is not list or g["unresolved"]:
        raise ValueError("unsupported partial or unresolved graph")
    nodes=g["nodes"]; edges=g["edges"]
    if type(nodes) is not list or not 1<=len(nodes)<=ceiling or type(edges) is not list or len(edges)>MAX_EDGES:
        raise ValueError("graph size bound")
    ids={};addresses=set();roots=[]
    for n in nodes:
        exact(n,"id address file name kind distance test")
        i=bounded_int(n["id"],0,MAX_NODES-1)
        distance=bounded_int(n["distance"],0,depth)
        f=n["file"]; name=n["name"]
        if (type(f) is not str or len(f)>256 or not PATH.fullmatch(f)
                or any(p in (".","..") for p in f.split("/"))
                or type(name) is not str or len(name)>256 or not NAME.fullmatch(name)
                or n["address"]!=f+"::"+name or n["kind"] not in ("function","method","class")
                or type(n["test"]) is not bool or i in ids or n["address"] in addresses):
            raise ValueError("invalid or duplicate symbol")
        ids[i]=n;addresses.add(n["address"])
        if distance==0:roots.append(i)
    if len(roots)!=1 or ids[roots[0]]["address"]!=g["focus"]:
        raise ValueError("invalid focus")
    root=roots[0];reverse=defaultdict(list);seen=set()
    for e in edges:
        if type(e) is not list or len(e)!=2:
            raise ValueError("invalid edge")
        a,b=(bounded_int(x,0,MAX_NODES-1) for x in e)
        if a not in ids or b not in ids or (a,b) in seen:
            raise ValueError("duplicate or dangling edge")
        seen.add((a,b));reverse[b].append(a)
    distances={root:0};q=deque([root])
    while q:
        at=q.popleft()
        for caller in reverse[at]:
            if caller not in distances:
                distances[caller]=distances[at]+1
                q.append(caller)
    if set(distances)!=set(ids) or any(distances[i]!=n["distance"] for i,n in ids.items()):
        raise ValueError("unreachable node or incorrect shortest distance")
    others=[n for i,n in ids.items() if i!=root]
    actual=dict(byDistance=dict(Counter(str(n["distance"]) for n in others)),
        files=len({n["file"] for n in others}),
        filesByDistance={str(d):len({n["file"] for n in others if n["distance"]==d})
                         for d in range(1,depth+1) if any(n["distance"]==d for n in others)},
        tests=sum(n["test"] for n in others),total=len(others),unresolved=0)
    if canonical(g["counts"])!=canonical(actual):
        raise ValueError("reported graph counts inconsistent")
    return dict(root=ids[root]["address"],nodes=len(ids),edges=len(edges),
        counts=actual,caller_files=sorted({n["file"] for n in others}),
        graph_sha256=hashlib.sha256(canonical(g)).hexdigest(),
        test_named_but_not_test_flag=sorted(n["address"] for n in others
            if n["name"].split(".")[-1].startswith("test_") and not n["test"]))

def study(v,rows):
    graph=validate(v)
    # Local R1 pin is independently verified, but is NOT the scanner's known pin.
    # Do not use R1 receipt() to invent an exact-source assertion.
    missing=sorted(set(graph["caller_files"])-set(rows))
    comparison=None if missing else measure(rows,"fixture",graph["caller_files"])
    return dict(schema="phi369.anc.semantic-graph-r2.v1",source_url=URL,
        reported_scanned_commits=v["reported_commits"],scanner_source_commit=None,
        comparison_source_commit=PIN,source_revision_match_verified=False,
        graph=graph,missing_local_paths=missing,exploratory_local_comparison=comparison,
        graph_internal_consistency_verified=True,scanner_provenance_verified=False,
        complete_dependency_recall_verified=False,token_savings_measured=False,
        execution_authorized=False,authorization_granted=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--observation",type=Path,required=True)
    a=p.parse_args()
    if a.observation.is_symlink() or not a.observation.is_file():
        raise ValueError("observation must be regular file")
    with a.observation.open("rb") as f:raw=f.read(MAX_BYTES+1)
    print(json.dumps(study(load(raw),inventory(a.repo)),sort_keys=True,indent=2))

if __name__=="__main__":main()
