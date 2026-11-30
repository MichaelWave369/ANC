"""Phase II P0: fixed Git-object inventory and lexical/full payload preflight.

No graph scanner, model execution, quality scoring or remote publication.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess

PIN="1d9a6ddf9681cf14a6be9d57895c6833cd739d9d"
TREE="b625101592972df083534ccd95a92056c3ba7c75"
PROTOCOL=Path(__file__).resolve().parents[1]/"docs/evidence/harbor-controlled-convergence-draft.json"
MAX_FILES=512
MAX_BLOB=512*1024
MAX_TOTAL=16*1024*1024
MAX_PACK=32*1024*1024
IDENTIFIER=re.compile(r"[A-Za-z_][A-Za-z0-9_]*",re.ASCII)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def git(root,*args):
    return subprocess.run(["git","--no-replace-objects","-C",str(root),*args],
        check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30).stdout

def inventory(root):
    if git(root,"rev-parse",PIN+"^{tree}").decode("ascii").strip()!=TREE:
        raise ValueError("source tree mismatch")
    rows={};total=0
    for entry in git(root,"ls-tree","-r","-z","--full-tree",PIN).split(b"\0"):
        if not entry:continue
        meta,p=entry.split(b"\t",1);mode,kind,oid=meta.decode("ascii").split()
        path=p.decode("utf-8")
        if not path.endswith(".py"):continue
        if kind!="blob" or mode not in ("100644","100755") or path in rows:
            raise ValueError("unexpected Python tree entry")
        size=int(git(root,"cat-file","-s",oid))
        if len(rows)>=MAX_FILES or not 0<=size<=MAX_BLOB or total+size>MAX_TOTAL:
            raise ValueError("source budget exceeded")
        raw=git(root,"cat-file","blob",oid)
        if len(raw)!=size or hashlib.sha1(b"blob "+str(size).encode()+b"\0"+raw).hexdigest()!=oid:
            raise ValueError("Git blob identity mismatch")
        raw.decode("utf-8");rows[path]=raw;total+=size
    if not rows:raise ValueError("empty source scope")
    return rows

def lexical(rows,symbol,definition):
    if type(symbol) is not str or not IDENTIFIER.fullmatch(symbol):
        raise ValueError("invalid identifier")
    if definition not in rows or not any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n.name==symbol for n in ast.parse(rows[definition]).body):
        raise ValueError("definition missing or changed")
    rx=re.compile(rb"(?<![A-Za-z0-9_])"+symbol.encode("ascii")+rb"(?![A-Za-z0-9_])")
    return sorted(p for p,b in rows.items() if rx.search(b))

def pack(rows,paths):
    if type(paths) is not list or not paths or len(paths)!=len(set(paths)) or any(p not in rows for p in paths):
        raise ValueError("invalid context path set")
    parts=[];size=0
    for p in sorted(paths):
        line=(json.dumps({"path":p,"source":rows[p].decode("utf-8")},sort_keys=True,
            ensure_ascii=False,separators=(",",":"))+"\n").encode("utf-8")
        size+=len(line)
        if size>MAX_PACK:raise ValueError("packed context bound")
        parts.append(line)
    return b"".join(parts)

def stats(rows,paths,enc):
    raw=pack(rows,paths)
    ids=enc.encode_ordinary(raw.decode("utf-8"))
    if enc.decode_bytes(ids)!=raw:raise AssertionError("token roundtrip")
    decoded={}
    for line in raw.split(b"\n")[:-1]:
        v=json.loads(line)
        if v["path"] in decoded:raise AssertionError("duplicate frame")
        decoded[v["path"]]=v["source"].encode("utf-8")
    if decoded!={p:rows[p] for p in paths}:raise AssertionError("frame roundtrip")
    return dict(paths=sorted(paths),files=len(paths),source_bytes=sum(len(rows[p]) for p in paths),
        packed_bytes=len(raw),packed_sha256=sha(raw),reference_tokens=len(ids),
        token_ids_sha256=sha(json.dumps(ids,separators=(",",":")).encode("ascii")))

def run(rows):
    import tiktoken
    if importlib.metadata.version("tiktoken")!="0.12.0":raise ValueError("reference tokenizer version")
    raw=PROTOCOL.read_bytes();p=json.loads(raw)
    if p["status"]!="PROPOSED_NOT_JOINTLY_APPROVED" or p["source"]["commit"]!=PIN or p["source"]["tree"]!=TREE:
        raise ValueError("protocol scope")
    enc=tiktoken.get_encoding("cl100k_base")
    full=stats(rows,sorted(rows),enc)
    pilots=[]
    for t in p["pilot_tasks"]:
        paths=lexical(rows,t["symbol"],t["definition"])
        pilots.append(dict(task_id=t["id"],symbol=t["symbol"],lexical=stats(rows,paths,enc)))
    return dict(schema="phi369.anc.harbor.controlled-preflight.v1",protocol_sha256=sha(raw),
        source_commit=PIN,source_tree=TREE,reference_tokenizer="cl100k_base",tokenizer_version="0.12.0",
        inventory=[dict(path=p,bytes=len(b),sha256=sha(b)) for p,b in sorted(rows.items())],
        full_python=full,pilot_lexical=pilots,semantic_graph_received=False,
        confirmatory_tasks_frozen=False,model_context_fit_verified=False,model_execution=False,
        quality_measured=False,joint_protocol_approved=False,publication_approved=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(inventory(a.repo)),sort_keys=True,indent=2))

if __name__=="__main__":main()
