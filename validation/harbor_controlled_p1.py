"""P1: bounded graph receipt adapter and local syntax-only smoke fixtures.

No MuseHub scan or provenance authentication, model calls, or quality claims.
"""
from __future__ import annotations
import argparse
import ast
from collections import defaultdict,deque
import importlib.metadata
import json
from pathlib import Path
import re
from validation.harbor_controlled_p0 import PIN,TREE,PROTOCOL,inventory,lexical,stats,sha

MAX_RECEIPT=512*1024
MAX_NODES=600
MAX_EDGES=3600
DEPTH=3
NODE_BUDGET=9
BYTE_BUDGET=32768
SCHEMA="phi369.anc.harbor.graph-receipt.draft.v1"
SHA=re.compile(r"[0-9a-f]{64}",re.ASCII)
LABEL=re.compile(r"[A-Za-z0-9_.:+-]{1,128}",re.ASCII)

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")

def load(raw):
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_RECEIPT:raise ValueError("receipt size")
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError("duplicate JSON field")
            d[k]=v
        return d
    def reject(_):raise ValueError("nonfinite number")
    return json.loads(raw,object_pairs_hook=unique,parse_constant=reject)

def exact(v,fields):
    if type(v) is not dict or set(v)!=set(fields.split()):raise ValueError("receipt fields")

def number(v,lo,hi):
    if type(v) is not int or not lo<=v<=hi:raise ValueError("integer bound")
    return v

def source_index(rows):
    # A definition index, NOT a name resolver. No Python source is executed.
    index={};bodies={}
    for path,raw in sorted(rows.items()):
        def visit(body,parent=()):
            for n in body:
                if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                    q=parent+(n.name,)
                    kind="class" if isinstance(n,ast.ClassDef) else "function"
                    address=f"{path}::"+ ".".join(q)+f":{n.lineno}"
                    index[address]=dict(address=address,path=path,name=".".join(q),
                        line=n.lineno,kind=kind,blob_sha256=sha(raw))
                    bodies[address]=n
                    visit(n.body,q)
                else:
                    # Include conditional definitions without descending into
                    # expressions. Preserve lexical scope, disambiguate by line.
                    visit([x for x in ast.iter_child_nodes(n) if isinstance(x,(ast.stmt,ast.ExceptHandler,ast.match_case))],parent)
        visit(ast.parse(raw).body)
    return index,bodies

def focus_for(task,index):
    matches=[a for a,n in index.items() if n["path"]==task["definition"] and n["name"]==task["symbol"]]
    if len(matches)!=1:raise ValueError("ambiguous pilot root")
    return matches[0]

def validate(v,task,index,*,source_commit=PIN,source_tree=TREE):
    exact(v,"schema origin scanner_version source_commit source_tree task_id focus direction depth truncated unresolved nodes edges")
    if (v["schema"]!=SCHEMA or v["origin"] not in ("LOCAL_SYNTAX_SMOKE","EXTERNAL_OPERATOR_SUPPLIED")
            or type(v["scanner_version"]) is not str or not LABEL.fullmatch(v["scanner_version"])
            or v["source_commit"]!=source_commit or v["source_tree"]!=source_tree or v["task_id"]!=task["id"]
            or v["focus"]!=focus_for(task,index) or v["direction"]!="caller_to_callee"
            or type(v["depth"]) is not int or v["depth"]!=DEPTH):
        raise ValueError("receipt identity or direction")
    if type(v["truncated"]) is not bool or type(v["unresolved"]) is not list or len(v["unresolved"])>MAX_EDGES:
        raise ValueError("completeness fields")
    if any(type(x) is not str or not 1<=len(x)<=512 for x in v["unresolved"]):
        raise ValueError("unresolved record")
    if type(v["nodes"]) is not list or not 1<=len(v["nodes"])<=MAX_NODES or type(v["edges"]) is not list or len(v["edges"])>MAX_EDGES:
        raise ValueError("graph bound")
    nodes={}
    for n in v["nodes"]:
        exact(n,"address path name line kind blob_sha256")
        a=n["address"]
        if (type(a) is not str or a not in index or a in nodes
                or type(n["line"]) is not int or n!=index[a]):
            raise ValueError("definition or source blob mismatch")
        nodes[a]=n
    root=v["focus"]
    if root not in nodes:raise ValueError("missing root")
    reverse=defaultdict(set);edges=set()
    for e in v["edges"]:
        if type(e) is not list or len(e)!=2 or any(type(x) is not str or x not in nodes for x in e) or tuple(e) in edges:
            raise ValueError("duplicate or dangling edge")
        a,b=e;edges.add((a,b));reverse[b].add(a)
    distances={root:0};q=deque([root])
    while q:
        b=q.popleft()
        for a in sorted(reverse[b]):
            if a not in distances:distances[a]=distances[b]+1;q.append(a)
    if set(distances)!=set(nodes) or max(distances.values())>DEPTH:
        raise ValueError("unreachable or out-of-depth node")
    return nodes,reverse,distances

def smoke(task,index,bodies,*,source_commit=PIN,source_tree=TREE):
    root=focus_for(task,index)
    # Same-spelling AST Call candidates only; not resolved call bindings.
    # Exclude nested bodies from each scope so a call is not counted twice.
    def calls(n):
        stack=list(n.body)
        while stack:
            x=stack.pop()
            if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef,ast.Lambda)):continue
            if isinstance(x,ast.Call) and ((isinstance(x.func,ast.Name) and x.func.id==task["symbol"])
                    or (isinstance(x.func,ast.Attribute) and x.func.attr==task["symbol"])):
                return True
            stack.extend(ast.iter_child_nodes(x))
        return False
    candidates=sorted(a for a,n in bodies.items() if a!=root and calls(n))
    if len(candidates)>=MAX_NODES:raise ValueError("smoke exceeds node cap")
    return dict(schema=SCHEMA,origin="LOCAL_SYNTAX_SMOKE",scanner_version="ast-named-call-v1",
        source_commit=source_commit,source_tree=source_tree,task_id=task["id"],focus=root,
        direction="caller_to_callee",depth=DEPTH,truncated=False,
        unresolved=["Same-spelling calls only; binding and transitive discovery not performed."],
        nodes=[dict(index[a]) for a in sorted([root,*candidates])],edges=[[a,root] for a in candidates])

def select(v,task,index,rows,*,source_commit=PIN,source_tree=TREE):
    nodes,reverse,distances=validate(v,task,index,source_commit=source_commit,source_tree=source_tree)
    root=v["focus"];frontier={root};chosen=[];files=set();used=0
    while frontier and len(chosen)<NODE_BUDGET:
        eligible=[]
        for a in frontier:
            p=nodes[a]["path"];cost=0 if p in files else len(rows[p])
            if used+cost<=BYTE_BUDGET:
                eligible.append(((cost!=0,cost,distances[a],a),a))
        if not eligible:break
        _,a=min(eligible);frontier.remove(a);chosen.append(a)
        p=nodes[a]["path"]
        if p not in files:files.add(p);used+=len(rows[p])
        frontier.update(reverse[a]-set(chosen))
    full=sorted({n["path"] for n in nodes.values()})
    return dict(full_paths=full,bounded_paths=sorted(files),selected_addresses=chosen,
        omitted_addresses=sorted(set(nodes)-set(chosen)),omitted_paths=sorted(set(full)-files),
        graph_nodes=len(nodes),graph_edges=len(v["edges"]),selected_source_bytes=used,
        root_fits=bool(chosen),truncated=v["truncated"],unresolved_count=len(v["unresolved"]),
        graph_complete_claimed=not v["truncated"] and not v["unresolved"],
        scanner_provenance_verified=False,edge_bindings_verified=False,
        complete_dependency_recall_verified=False)

def run(rows,external=None):
    import tiktoken
    if importlib.metadata.version("tiktoken")!="0.12.0":raise ValueError("reference tokenizer version")
    p=json.loads(PROTOCOL.read_bytes());idx,bodies=source_index(rows)
    enc=tiktoken.get_encoding("cl100k_base")
    tasks=p["pilot_tasks"]
    if external is not None:
        exact(external,"schema receipts")
        if external["schema"]!="phi369.anc.harbor.graph-batch.draft.v1" or type(external["receipts"]) is not list or len(external["receipts"])!=len(tasks):
            raise ValueError("batch coverage")
        vs=external["receipts"]
        if [v.get("task_id") for v in vs]!=[t["id"] for t in tasks] or any(v.get("origin")!="EXTERNAL_OPERATOR_SUPPLIED" for v in vs):
            raise ValueError("batch identity")
    else:vs=[smoke(t,idx,bodies) for t in tasks]
    results=[]
    for t,v in zip(tasks,vs):
        s=select(v,t,idx,rows)
        results.append(dict(task_id=t["id"],origin=v["origin"],scanner_version_claim=v["scanner_version"],
            graph_receipt_sha256=sha(canonical(v)),selection=s,
            lexical=stats(rows,lexical(rows,t["symbol"],t["definition"]),enc),
            graph_full=stats(rows,s["full_paths"],enc),
            graph_bounded=stats(rows,s["bounded_paths"],enc) if s["root_fits"] else None,
            disposition="HELD_UNRESOLVED_OR_TRUNCATED" if v["unresolved"] or v["truncated"] else "HELD_PROVENANCE_AND_PROTOCOL_REVIEW"))
    return dict(schema="phi369.anc.harbor.graph-preflight.v1",source_commit=PIN,source_tree=TREE,
        reference_tokenizer="cl100k_base",tokenizer_version="0.12.0",
        candidate_policy="frontier locality, 9 symbols, 32768 unique source bytes, proposed only",
        receipt_origin="LOCAL_SYNTAX_SMOKE" if external is None else "EXTERNAL_OPERATOR_SUPPLIED",
        source_metadata_and_definition_identity_checked=True,scanner_provenance_verified=False,
        musehub_scan_verified=False,complete_dependency_recall_verified=False,
        model_execution=False,quality_measured=False,joint_protocol_approved=False,
        publication_approved=False,results=results)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--external",type=Path)
    a=p.parse_args()
    external=None
    if a.external:
        if a.external.is_symlink() or not a.external.is_file():raise ValueError("regular receipt required")
        with a.external.open("rb") as f:external=load(f.read(MAX_RECEIPT+1))
    print(json.dumps(run(inventory(a.repo),external),sort_keys=True,indent=2))

if __name__=="__main__":main()
