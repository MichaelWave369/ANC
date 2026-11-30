"""HARBOR semantic context R1: offline comparison, not a semantic scanner.

Measure exact Python source bytes and known caller-file inclusion against
operator-supplied candidate paths. No model invocation, Muse API, dispatch,
or permission. Known anchors are a small reviewed subset, NOT a recall oracle.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

PIN = "1b0833692aa48f87c566a23044aa944ab0f17832"
TREE = "4c2a03136d88056db0a8055d136ca2a1d0f28ecf"
MAX_FILES = 512
MAX_BLOB = 512 * 1024
MAX_TOTAL = 16 * 1024 * 1024
MAX_RECEIPT = 128 * 1024
TARGETS = {
    "fixture": ("validation/economic_mesh_p3.py", (
        "validation/rust_backend_r7c.py", "validation/admitted_reuse_s5b.py",
        "validation/stream_net_s5a.py", "validation/scoped_projection_s1.py")),
    "analyze_snapshot": ("anc/integrations/economic_backend_r7c.py", (
        "validation/rust_backend_r7c.py", "validation/stream_net_s5a.py",
        "validation/scoped_projection_s1.py")),
    "ThreatSignal": ("anc/core/models.py", (
        "anc/detectors/contamination.py", "anc/detectors/injection.py",
        "anc/detectors/output.py", "tests/test_core_models.py")),
}

def sha(b): return hashlib.sha256(b).hexdigest()
def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=30).stdout

def inventory(root):
    if git(root, "rev-parse", PIN+"^{tree}").decode().strip()!=TREE:
        raise ValueError("pinned source tree mismatch")
    rows={}
    total=0
    for entry in git(root, "ls-tree", "-r", "-z", "--full-tree", PIN).split(b"\0"):
        if not entry: continue
        meta, rawpath=entry.split(b"\t",1)
        mode, kind, oid=meta.decode("ascii").split()
        path=rawpath.decode("utf-8")
        if not path.endswith(".py"): continue
        if kind!="blob" or mode not in ("100644","100755") or path in rows:
            raise ValueError("unexpected Python tree entry")
        size=int(git(root,"cat-file","-s",oid))
        if len(rows)>=MAX_FILES or not 0<=size<=MAX_BLOB or total+size>MAX_TOTAL:
            raise ValueError("source census budget exceeded")
        raw=git(root,"cat-file","blob",oid)
        if len(raw)!=size or hashlib.sha1(b"blob "+str(size).encode()+b"\0"+raw).hexdigest()!=oid:
            raise ValueError("source bytes mismatch")
        raw.decode("utf-8")
        rows[path]=raw
        total+=size
    return rows

def test_method_names(raw):
    tree=ast.parse(raw)
    return sorted({n.name for n in ast.walk(tree)
                   if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))
                   and n.name.startswith("test_")})

def has_named_call(raw, name):
    return any(isinstance(n,ast.Call) and
               ((isinstance(n.func,ast.Name) and n.func.id==name) or
                (isinstance(n.func,ast.Attribute) and n.func.attr==name))
               for n in ast.walk(ast.parse(raw)))

def measure(rows, target, selected=None):
    if type(target) is not str or target not in TARGETS: raise ValueError("unknown target")
    definition,anchors=TARGETS[target]
    if not all(p in rows for p in (definition,*anchors)): raise ValueError("missing anchor")
    if not any(isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==target
               for n in ast.parse(rows[definition]).body): raise ValueError("definition drift")
    if not all(has_named_call(rows[p],target) for p in anchors): raise ValueError("anchor drift")
    rx=re.compile(rb"(?<![A-Za-z0-9_])"+target.encode("ascii")+rb"(?![A-Za-z0-9_])")
    lexical=sorted(p for p,b in rows.items() if rx.search(b))
    def stats(paths):
        return dict(files=len(paths),bytes=sum(len(rows[p]) for p in paths),
                    paths=[dict(path=p,bytes=len(rows[p]),sha256=sha(rows[p])) for p in sorted(paths)])
    result=dict(target=target,definition=definition,known_direct_caller_files=list(anchors),
                lexical=stats(lexical),known_anchors_missing_from_lexical=sorted(set(anchors)-set(lexical)),
                lexical_test_named_functions={p:test_method_names(rows[p]) for p in lexical
                    if test_method_names(rows[p])},
                candidate=None)
    if selected is not None:
        if type(selected) is not list or not 1<=len(selected)<=MAX_FILES or any(type(p) is not str or p not in rows for p in selected) or len(set(selected))!=len(selected):
            raise ValueError("invalid or duplicate candidate Python paths")
        context=sorted(set(selected)|{definition})
        missing=sorted(set(anchors)-set(context))
        result["candidate"]=dict(reported=stats(selected),context_with_definition=stats(context),
            known_anchor_files_missing=missing,known_anchor_gate_passed=not missing,
            definition_added=definition not in selected,
            file_delta_vs_lexical=len(context)-len(lexical),
            byte_delta_vs_lexical=sum(len(rows[p]) for p in context)-sum(len(rows[p]) for p in lexical),
            candidate_not_in_lexical=sorted(set(context)-set(lexical)),
            lexical_not_in_candidate=sorted(set(lexical)-set(context)))
    return result

def receipt(raw):
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_RECEIPT: raise ValueError("receipt byte bound")
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError("duplicate receipt field")
            d[k]=v
        return d
    v=json.loads(raw,object_pairs_hook=unique)
    if type(v) is not dict or set(v)!={"schema","source_commit","target","paths"} or v["schema"]!="phi369.anc.semantic-candidates.r1.v1" or v["source_commit"]!=PIN:
        raise ValueError("unrecognized receipt or stale source pin")
    if type(v["target"]) is not str or v["target"] not in TARGETS: raise ValueError("unknown target")
    if type(v["paths"]) is not list: raise ValueError("paths must be a list")
    return v

def report(rows, candidate=None):
    results=[measure(rows,target,candidate["paths"] if candidate is not None and candidate["target"]==target else None)
             for target in TARGETS]
    return dict(schema="phi369.anc.semantic-context.r1.v1",source_commit=PIN,source_tree=TREE,
        python_files=len(rows),python_bytes=sum(map(len,rows.values())),
        results=results,candidate_origin="OPERATOR_SUPPLIED_UNAUTHENTICATED" if candidate else None,
        complete_dependency_recall_verified=False,musehub_results_verified=False,
        token_savings_measured=False,gpu_savings_measured=False,
        authorization_granted=False,execution_authorized=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--candidate",type=Path)
    a=p.parse_args()
    candidate=None
    if a.candidate:
        f=a.candidate
        if f.is_symlink() or not f.is_file() or f.stat().st_size>MAX_RECEIPT:raise ValueError("candidate file bound")
        with f.open("rb") as handle: candidate=receipt(handle.read(MAX_RECEIPT+1))
    print(json.dumps(report(inventory(a.repo),candidate),sort_keys=True,indent=2))

if __name__=="__main__":main()
