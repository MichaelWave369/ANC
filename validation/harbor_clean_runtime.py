"""Clean-source local GGUF census and explicitly approved four-arm public pilot."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import secrets
from validation.harbor_clean_baseline import PIN,TREE,PROTOCOL,inventory
from validation.harbor_clean_pilot import tasks_for,recheck_rubric,plan,FULL_PAYLOAD_SHA
from validation.harbor_controlled_p0 import inventory as historical_inventory,pack,sha
from validation.harbor_controlled_p1 import canonical
from validation.harbor_controlled_p2a import ARMS,RUBRIC
from validation.harbor_controlled_p2b import digest_field,bounded
from validation.harbor_controlled_p2c import RENDERER,MAX_CONTEXT,model_hash,measurement,train_context
from validation.harbor_controlled_p2d import SETTINGS,run_arms,split_review,write_new

APPROVAL="RUN_CLEAN_LOCAL_PUBLIC_PILOT"

def prepare_cases(root):
    rows,_,_=inventory(root)
    if sha(pack(rows,sorted(rows)))!=FULL_PAYLOAD_SHA:
        raise ValueError("clean baseline payload drift")
    tasks=tasks_for()
    _,anchors=recheck_rubric(historical_inventory(root),rows,tasks)
    if len(anchors)!=18:raise ValueError("rubric anchor coverage")
    cases={}
    for task,arm,p,v,g in plan(rows,tasks):
        if v["source_commit"]!=PIN or v["source_tree"]!=TREE or v["origin"]!="LOCAL_SYNTAX_SMOKE":
            raise ValueError("clean local graph identity")
        key=(task["id"],arm)
        if key in cases:raise ValueError("duplicate input")
        cases[key]=p
    if tuple(cases)!=tuple((t["id"],a) for t in tasks for a in ARMS):
        raise ValueError("clean input coverage")
    return rows,tasks,cases,anchors

def census(backend,cases,profile):
    arch,trained=train_context(backend)
    if profile["effective_context"]>trained:raise ValueError("capacity exceeds declared training context")
    records={}
    for (task,arm),p in cases.items():
        if p["task_id"]!=task or arm not in ARMS:raise ValueError("case identity")
        records[(task,arm)]=measurement(backend,p,profile)
    return arch,trained,records

def selected_task(cases,records,task):
    if task not in {f"P{i:02}" for i in range(1,7)}:raise ValueError("public pilot task")
    inputs={a:cases[(task,a)] for a in ARMS}
    measured={a:records[(task,a)] for a in ARMS}
    return inputs,measured,all(m["capacity"]["arithmetic_fits"] for m in measured.values())

def local_run(root,model,digest,version,capacity,reserve,out,gpu_layers=0,task=None,approval=None):
    if (task is None and approval is not None) or (task is not None and approval!=APPROVAL):
        raise ValueError("generation requires explicit clean public pilot approval")
    digest_field(digest);bounded(capacity,512,MAX_CONTEXT);bounded(reserve,1,8192)
    if reserve>=capacity or type(gpu_layers) is not int or not -1<=gpu_layers<=256:
        raise ValueError("runtime bounds")
    if not version or importlib.metadata.version("llama-cpp-python")!=version or model_hash(model)!=digest:
        raise ValueError("model/runtime identity mismatch")
    rows,tasks,cases,anchors=prepare_cases(root)
    if task is not None and task not in {t["id"] for t in tasks}:raise ValueError("unknown task")
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    private=out/"operator-only";private.mkdir(mode=0o700)
    from llama_cpp import Llama
    profile=dict(model_digest=digest,tokenizer_digest=digest,template_digest=sha(RENDERER),
        effective_context=capacity,output_reserve=reserve)
    identity=dict(source_commit=PIN,source_tree=TREE,full_payload_sha256=FULL_PAYLOAD_SHA,
        protocol_sha256=sha(PROTOCOL.read_bytes()),historical_rubric_sha256=sha(RUBRIC.read_bytes()),
        anchor_checks_sha256=sha(canonical(anchors)),llama_cpp_python_version=version,
        platform=platform.platform(),python=platform.python_version(),profile=profile,
        requested_gpu_layers=gpu_layers,renderer="RAW_JSON_MESSAGES_V1_NOT_MODEL_CHAT_TEMPLATE")
    write_new(private/"run-start.json",dict(identity=identity,task_id=task,
        generation_requested=task is not None,settings=SETTINGS))
    vocab=Llama(model_path=str(model),vocab_only=True,n_ctx=512,n_gpu_layers=0,verbose=False)
    try:arch,trained,records=census(vocab,cases,profile)
    finally:vocab.close()
    if model_hash(model)!=digest:raise ValueError("model changed after census")
    measured=[dict(arm=a,**records[(t,a)]) for t,a in cases]
    fit={t["id"]:selected_task(cases,records,t["id"])[2] for t in tasks}
    write_new(private/"census.json",dict(identity=identity,architecture=arch,
        declared_training_context=trained,measurements=measured,all_arm_arithmetic_fit=fit,
        actual_local_tokenizer_counted=True,runtime_capacity_verified=False,
        model_execution=False))
    summary=dict(schema="phi369.anc.harbor.clean-runtime.v1",identity=identity,
        measured_inputs=len(measured),arithmetic_fit_count=sum(m["capacity"]["arithmetic_fits"] for m in measured),
        all_arm_arithmetic_fit=fit,task_id=task,model_execution_attempted=False,
        local_syntax_not_musehub=True,human_quality_measured=False,
        confirmatory_results=False,joint_protocol_approved=False,publication_approved=False)
    if task is not None:
        inputs,ms,eligible=selected_task(cases,records,task)
        key=secrets.token_bytes(32);order=list(ARMS);secrets.SystemRandom().shuffle(order)
        write_new(private/"pilot-start.json",dict(task_id=task,order=order,private_run_key=key.hex()))
        if not eligible:
            results={a:dict(status="HELD_ALL_ARM_CAPACITY",response=None) for a in order}
        else:
            if model_hash(model)!=digest:raise ValueError("model changed before generation")
            runtime=Llama(model_path=str(model),vocab_only=False,n_ctx=capacity,n_batch=128,
                n_gpu_layers=gpu_layers,verbose=False)
            try:
                if train_context(runtime)!=(arch,trained):raise ValueError("runtime metadata drift")
                summary["model_execution_attempted"]=True
                results=run_arms(runtime,rows,inputs,ms,profile,order)
            finally:runtime.close()
        if model_hash(model)!=digest:raise ValueError("model changed; no reviewer release")
        question=next(t for t in tasks if t["id"]==task)
        packets,mapping=split_review(question,inputs,ms,results,key)
        write_new(private/"mapping.json",dict(identity=identity,task_id=task,order=order,entries=mapping))
        review=out/"reviewer";review.mkdir(mode=0o700)
        write_new(review/"packet.json",dict(schema="phi369.anc.harbor.clean-public-pilot-review.v1",
            source_commit=PIN,source_tree=TREE,packets=packets,human_quality_measured=False))
        summary.update(statuses={a:r["status"] for a,r in results.items()},
            valid_responses=sum(r["response"] is not None for r in results.values()))
    write_new(private/"summary.json",summary)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--model",type=Path,required=True)
    p.add_argument("--sha256",required=True);p.add_argument("--llama-version",required=True)
    p.add_argument("--context",type=int,required=True);p.add_argument("--reserve",type=int,default=2048)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--gpu-layers",type=int,default=0)
    p.add_argument("--task",choices=[f"P{i:02}" for i in range(1,7)])
    p.add_argument("--approval",choices=[APPROVAL]);a=p.parse_args()
    if bool(a.task)!=bool(a.approval):p.error("task and generation approval must be supplied together")
    print(json.dumps(local_run(a.repo,a.model,a.sha256,a.llama_version,a.context,
        a.reserve,a.out,a.gpu_layers,a.task,a.approval),sort_keys=True,indent=2))

if __name__=="__main__":main()
