"""Clean candidate corpus, distinct from historical P0 and its evidence."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from validation.harbor_controlled_p0 import git,sha,lexical,stats,MAX_FILES,MAX_BLOB,MAX_TOTAL
from validation.active_scope_guard import hits

PIN="9a074bf23a3edd7df1584c4c1d07ff3d43b5216e"
TREE="90a5384b1f123e2a8b2de91288137a929d3c4eb2"
PROTOCOL=Path(__file__).resolve().parents[1]/"docs/evidence/harbor-controlled-clean-draft.json"
EXCLUDED=(
    "tests/test_active_scope_guard.py",
    "tests/test_harbor_controlled_p0.py",
    "tests/test_harbor_controlled_p1.py",
    "tests/test_harbor_controlled_p2a.py",
    "tests/test_harbor_controlled_p2b.py",
    "tests/test_harbor_controlled_p2c.py",
    "tests/test_harbor_controlled_p2d.py",
    "validation/active_scope_guard.py",
    "validation/harbor_controlled_p0.py",
    "validation/harbor_controlled_p1.py",
    "validation/harbor_controlled_p2a.py",
    "validation/harbor_controlled_p2b.py",
    "validation/harbor_controlled_p2c.py",
    "validation/harbor_controlled_p2d.py",
)

def inventory(root):
    if git(root,"rev-parse",PIN+"^{tree}").decode("ascii").strip()!=TREE:
        raise ValueError("clean source tree mismatch")
    rows={};excluded=[];total=0;tracked=0
    for entry in git(root,"ls-tree","-r","-z","--full-tree",PIN).split(b"\0"):
        if not entry:continue
        meta,p=entry.split(b"\t",1);mode,kind,oid=meta.decode("ascii").split()
        path=p.decode("utf-8");tracked+=1
        if kind!="blob" or mode not in ("100644","100755"):
            raise ValueError("unreviewed tree entry")
        size=int(git(root,"cat-file","-s",oid))
        if not 0<=size<=MAX_BLOB:raise ValueError("blob bound")
        raw=git(root,"cat-file","blob",oid)
        if len(raw)!=size or hashlib.sha1(b"blob "+str(size).encode()+b"\0"+raw).hexdigest()!=oid:
            raise ValueError("Git blob identity mismatch")
        if hits(path,raw):raise ValueError("scope guard violation: "+path)
        if not path.endswith(".py"):continue
        if path in EXCLUDED:
            excluded.append(dict(path=path,sha256=sha(raw),bytes=size))
            continue
        if path in rows or len(rows)>=MAX_FILES or total+size>MAX_TOTAL:
            raise ValueError("corpus bounds")
        raw.decode("utf-8");rows[path]=raw;total+=size
    if tracked!=308 or len(rows)!=113 or total!=511322 or sorted(x["path"] for x in excluded)!=sorted(EXCLUDED):
        raise ValueError("clean census mismatch")
    return rows,excluded,tracked

def run(root):
    import tiktoken
    if importlib.metadata.version("tiktoken")!="0.12.0":raise ValueError("reference tokenizer version")
    raw=PROTOCOL.read_bytes();p=json.loads(raw)
    if (p["status"]!="PROPOSED_NOT_JOINTLY_APPROVED" or p["source"]["commit"]!=PIN or
        p["source"]["tree"]!=TREE or p["source"]["expected_files"]!=113 or
        p["source"]["expected_source_bytes"]!=511322):
        raise ValueError("candidate protocol drift")
    rows,excluded,tracked=inventory(root)
    enc=tiktoken.get_encoding("cl100k_base")
    return dict(schema="phi369.anc.harbor.clean-baseline.v1",source_commit=PIN,source_tree=TREE,
        protocol_sha256=sha(raw),tracked_entries_checked=tracked,scope_guard_findings=0,
        excluded_python=excluded,inventory=[dict(path=k,bytes=len(v),sha256=sha(v)) for k,v in sorted(rows.items())],
        full_python=stats(rows,sorted(rows),enc),
        pilot_lexical=[dict(task_id=t["id"],symbol=t["symbol"],
            lexical=stats(rows,lexical(rows,t["symbol"],t["definition"]),enc)) for t in p["pilot_tasks"]],
        historical_source_commit=p["historical_protocol_commit"],scope_changed=True,
        reference_tokenizer="cl100k_base",tokenizer_version="0.12.0",
        same_revision_graph_received=False,actual_model_context_fit_verified=False,
        model_execution=False,quality_measured=False,joint_protocol_approved=False,publication_approved=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.repo),sort_keys=True,indent=2))

if __name__=="__main__":main()
