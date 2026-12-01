"""Clean-corpus graph and prompt preflight; no live scanner or model calls."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
from validation.harbor_clean_baseline import PIN,TREE,PROTOCOL,inventory
from validation.harbor_controlled_p0 import inventory as historical_inventory
from validation.harbor_controlled_p0 import lexical,stats,sha
from validation.harbor_controlled_p1 import source_index,smoke,select,canonical,exact,load,MAX_RECEIPT
from validation.harbor_controlled_p2a import ARMS,RUBRIC,rubric_for,lines,coverage
from validation.harbor_controlled_p2b import prepare,context_check,receipt_for_fixture

BATCH_SCHEMA="phi369.anc.harbor.clean-graph-batch.draft.v1"
BASELINE_REPORT_SHA="814e85c455645ebd846b63f314ad68e6ba920376d5eacdf44dc4aeca63bd8096"
FULL_PAYLOAD_SHA="ff31ae4e33bc3ac93472f46e2b5b61ad148e2d45252175fe19fe7764702e8df4"

def tasks_for():
    p=load(PROTOCOL.read_bytes())
    if (p["schema"]!="phi369.anc.harbor.controlled-convergence.clean-draft.v1" or
        p["status"]!="PROPOSED_NOT_JOINTLY_APPROVED" or
        p["source"]["commit"]!=PIN or p["source"]["tree"]!=TREE or
        p["quality_evaluation_authorized"] is not False):
        raise ValueError("clean candidate protocol scope")
    tasks=p["pilot_tasks"]
    if [t["id"] for t in tasks]!=[f"P{i:02}" for i in range(1,7)]:
        raise ValueError("pilot coverage")
    return tasks

def recheck_rubric(old,rows,tasks):
    # Historical rubric is not relabeled. Independently check full file
    # identity and line spans before carrying forward public pilot anchors.
    rubrics=rubric_for(old,tasks)
    checked=[]
    for task in tasks:
        for item in rubrics[task["id"]]:
            p=item["path"]
            if p not in rows or old[p]!=rows[p]:
                raise ValueError("public rubric source changed; manual review required")
            span=lines(rows,p,item["start"],item["end"])
            checked.append(dict(task_id=task["id"],item_id=item["id"],path=p,
                blob_sha256=sha(rows[p]),span_sha256=sha(span.encode("utf-8"))))
    return rubrics,checked

def graph_for(task,idx,bodies,rows,external=None):
    if external is None:
        v=smoke(task,idx,bodies,source_commit=PIN,source_tree=TREE)
    else:
        v=external
        if type(v) is not dict or v.get("origin")!="EXTERNAL_OPERATOR_SUPPLIED":
            raise ValueError("external origin")
    s=select(v,task,idx,rows,source_commit=PIN,source_tree=TREE)
    if not s["root_fits"]:raise ValueError("root exceeds candidate budget")
    return v,s

def receipts_for(external,tasks):
    if external is None:return [None]*len(tasks)
    exact(external,"schema source_commit source_tree receipts")
    if (external["schema"]!=BATCH_SCHEMA or external["source_commit"]!=PIN or
        external["source_tree"]!=TREE or type(external["receipts"]) is not list or
        len(external["receipts"])!=len(tasks)):
        raise ValueError("clean batch identity")
    if any(type(v) is not dict or v.get("task_id")!=t["id"] for v,t in zip(external["receipts"],tasks)):
        raise ValueError("batch task order")
    return external["receipts"]

def plan(rows,tasks,external=None):
    idx,bodies=source_index(rows)
    for task,receipt in zip(tasks,receipts_for(external,tasks)):
        v,g=graph_for(task,idx,bodies,rows,receipt)
        paths=(sorted(rows),lexical(rows,task["symbol"],task["definition"]),
            g["full_paths"],g["bounded_paths"])
        # External graph claims remain held. They are not local syntax
        # arms or authenticated MuseHub results.
        arms=ARMS if receipt is None else ("FULL_PYTHON","LEXICAL","EXTERNAL_GRAPH_HELD","EXTERNAL_BOUNDED_HELD")
        for arm,chosen in zip(arms,paths):
            yield task,arm,prepare(task,rows,chosen),v,g

def run(root,external=None):
    import tiktoken
    if importlib.metadata.version("tiktoken")!="0.12.0":raise ValueError("reference tokenizer version")
    rows,_,_=inventory(root);old=historical_inventory(root);tasks=tasks_for()
    rubrics,checked=recheck_rubric(old,rows,tasks)
    enc=tiktoken.get_encoding("cl100k_base")
    full=stats(rows,sorted(rows),enc)
    if full["packed_sha256"]!=FULL_PAYLOAD_SHA or full["reference_tokens"]!=139529:
        raise ValueError("clean baseline payload drift")
    profile=dict(model_digest="a"*64,tokenizer_digest="b"*64,template_digest="c"*64,
        effective_context=32768,output_reserve=2048)
    results=[]
    for task,arm,p,v,g in plan(rows,tasks,external):
        c=stats(rows,p["paths"],enc)
        if c["packed_sha256"]!=p["payload_sha256"]:raise AssertionError("payload binding")
        limit=profile["effective_context"]-profile["output_reserve"]
        fit=context_check(p,profile,receipt_for_fixture(p,profile,limit))
        overflow=context_check(p,profile,receipt_for_fixture(p,profile,limit+1))
        if not fit["arithmetic_fits"] or overflow["arithmetic_fits"]:raise AssertionError("capacity controls")
        results.append(dict(task_id=task["id"],arm=arm,origin=v["origin"],
            graph_receipt_sha256=sha(canonical(v)),graph_selection=g,
            context=c,messages_sha256=p["messages_sha256"],
            reviewed_anchor_coverage=coverage(rubrics[task["id"]],p["paths"]),
            fit_fixture=fit,overflow_fixture=overflow,
            disposition="HELD_UNRESOLVED_OR_TRUNCATED" if v["unresolved"] or v["truncated"] else "HELD_PROVENANCE_AND_PROTOCOL_REVIEW"))
    if len(results)!=24 or len(checked)!=18:raise AssertionError("case coverage")
    return dict(schema="phi369.anc.harbor.clean-pilot-preflight.v1",
        source_commit=PIN,source_tree=TREE,prior_baseline_report_sha256=BASELINE_REPORT_SHA,
        historical_rubric_sha256=sha(RUBRIC.read_bytes()),rubric_anchor_checks=checked,
        prepared_inputs=24,synthetic_capacity_controls=48,results=results,
        local_syntax_not_musehub=external is None,external_receipts_supplied=external is not None,
        scanner_provenance_verified=False,edge_bindings_verified=False,
        actual_tokenizer_measured=False,model_execution=False,quality_measured=False,
        joint_protocol_approved=False,publication_approved=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--external",type=Path);a=p.parse_args()
    external=None
    if a.external:
        if a.external.is_symlink() or not a.external.is_file():raise ValueError("regular receipt required")
        with a.external.open("rb") as f:external=load(f.read(MAX_RECEIPT+1))
    print(json.dumps(run(a.repo,external),sort_keys=True,indent=2))

if __name__=="__main__":main()
