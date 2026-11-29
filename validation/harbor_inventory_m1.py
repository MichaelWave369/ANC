"""HARBOR M1: offline inventory of the pinned Git publication candidate.

Never reads working-tree files, credentials, or Git history beyond the named
snapshot. No MuseHub requests or writes. Heuristic flags are review prompts,
not a security scan or publication clearance.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

SOURCE = "857d2000248b801a154a7ade44af4de70b38f173"
TREE = "e14b0baaee979c3f48c3a560666720aeb140956a"
MAX_FILES = 1024
MAX_BLOB = 8 * 1024 * 1024
MAX_TOTAL = 64 * 1024 * 1024
SENSITIVE = re.compile(
    r"(?:^|/)(?:\.env(?:\..*)?|.*\.(?:pem|key|pfx|p12|sqlite3?|db)|"
    r"credentials(?:\..*)?|secrets?(?:\..*)?|id_(?:rsa|ed25519))$", re.I)
GENERATED = {".git",".muse","build","dist","target","node_modules",
             "__pycache__","out",".venv"}
MARKERS = (
    ("private_key_header", re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("github_token_like", re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")),
    ("aws_access_id_like", re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}")),
)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("ascii")

def git(root,*args):
    return subprocess.run(["git","-C",str(root),*args],check=True,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout

def flags(path,mode,raw):
    result=[]
    if mode not in ("100644","100755"):result.append("nonregular_mode")
    if SENSITIVE.search(path):result.append("sensitive_filename")
    if set(path.split("/")) & GENERATED:result.append("generated_path")
    try:
        raw.decode("utf-8")
        text=b"\x00" not in raw
    except UnicodeDecodeError:
        text=False
    if not text:result.append("binary_or_nonutf8_manual_review")
    for label,pattern in MARKERS:
        if pattern.search(raw):result.append(label)
    return result

def run(root):
    root=Path(root)
    if git(root,"rev-parse",SOURCE+"^{tree}").decode().strip()!=TREE:
        raise RuntimeError("unexpected source tree")
    entries=git(root,"ls-tree","-r","-z","--full-tree",SOURCE).split(b"\x00")
    if entries[-1]!=b"":raise RuntimeError("invalid tree listing")
    entries.pop()
    if not 1<=len(entries)<=MAX_FILES:raise ValueError("candidate file count")
    rows=[];total=0
    for entry in entries:
        meta,path_bytes=entry.split(b"\t",1)
        mode,kind,oid=meta.decode("ascii").split(" ")
        path=path_bytes.decode("utf-8","strict")
        if (not path or path.startswith("/") or
                any(p in ("",".","..") for p in path.split("/")) or
                any(ord(c)<32 or ord(c)==127 for c in path)):
            raise ValueError("unexpected path")
        if kind!="blob" or mode not in ("100644","100755"):
            raise ValueError("nonregular candidate entry")
        size=int(git(root,"cat-file","-s",oid))
        if not 0<=size<=MAX_BLOB or total+size>MAX_TOTAL:
            raise ValueError("candidate blob budget")
        raw=git(root,"cat-file","blob",oid)
        if len(raw)!=size:raise ValueError("blob size mismatch")
        object_bytes=b"blob "+str(size).encode("ascii")+b"\x00"+raw
        if hashlib.sha1(object_bytes).hexdigest()!=oid:
            raise ValueError("Git blob mismatch")
        total+=size
        rows.append(dict(path=path,mode=mode,git_blob=oid,bytes=size,
                         sha256=sha(raw),review_flags=flags(path,mode,raw)))
    if len({r["path"] for r in rows})!=len(rows):
        raise ValueError("duplicate path")
    rows.sort(key=lambda r:r["path"])
    body=dict(schema="phi369.anc.harbor.inventory.m1.v1",
        source_commit=SOURCE,source_tree=TREE,files=len(rows),total_bytes=total,
        flagged_files=sum(bool(r["review_flags"]) for r in rows),entries=rows,
        review_status="HUMAN_REVIEW_REQUIRED",maintainer_instructions_reviewed=False,
        protocol_selected=False,history_audited=False,license_review_completed=False,
        security_audit_completed=False,publication_authorized=False,published=False,
        payment_authority=False,real_funds=False)
    return {**body,"inventory_sha256":sha(canonical(body))}

def self_test():
    assert flags("README.md","100644",b"hello")==[]
    assert "sensitive_filename" in flags(".env.local","100644",b"hello")
    assert "generated_path" in flags("target/example","100644",b"hello")
    assert "binary_or_nonutf8_manual_review" in flags("image.png","100644",b"\xff")
    marker=b"-----BEGIN "+b"PRIVATE KEY-----"
    assert "private_key_header" in flags("example.txt","100644",marker)
    assert "github_token_like" in flags("example.txt","100644",b"ghp_"+b"x"*36)
    assert "nonregular_mode" in flags("link","120000",b"file")
    return 7

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--git-dir",type=Path,required=True)
    a=parser.parse_args()
    assert self_test()==7
    print(json.dumps(run(a.git_dir),sort_keys=True,indent=2))
