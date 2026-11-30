"""P2d: explicit local four-arm public pilot, never confirmatory.
Native calls are opt-in; tests use fake backends. No network or tools.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import secrets
import time
from validation.harbor_controlled_p0 import PIN,TREE,PROTOCOL,inventory,sha
from validation.harbor_controlled_p1 import canonical
from validation.harbor_controlled_p2a import ARMS,MAX_RESPONSE,check_response,blind_id
from validation.harbor_controlled_p2b import plan,digest_field,bounded
from validation.harbor_controlled_p2c import RENDERER,MAX_CONTEXT,model_hash,ids_for,measurement,train_context

APPROVAL="RUN_LOCAL_PUBLIC_PILOT"
SETTINGS=dict(temperature=0.0,top_k=1,top_p=1.0,repeat_penalty=1.0,seed=369,echo=False,stream=False)

def chosen_inputs(rows,task_id):
    if task_id not in {f"P{i:02}" for i in range(1,7)}:raise ValueError("public pilot only")
    selected={arm:p for arm,p in plan(rows) if p["task_id"]==task_id}
    if tuple(selected)!=ARMS:raise ValueError("four-arm coverage")
    return selected

def measure_all(backend,inputs,profile):
    return {arm:measurement(backend,p,profile) for arm,p in inputs.items()}

def generate_one(backend,p,m,profile,rows):
    _,ids=ids_for(backend,p)
    rec=m["receipt"]
    if (rec["messages_sha256"]!=p["messages_sha256"] or
        rec["model_prompt_tokens"]!=len(ids) or m["token_ids_sha256"]!=sha(canonical(ids)) or
        rec["rendered_prompt_sha256"]!=sha(ids_for(backend,p)[0])):
        raise ValueError("tokenizer/input drift")
    context=backend.n_ctx();reserve=profile["output_reserve"]
    if type(context) is not int or context!=profile["effective_context"] or len(ids)+reserve>context:
        raise ValueError("runtime context mismatch or overflow")
    backend.reset()
    if backend.n_tokens!=0:raise RuntimeError("reset failed")
    t=time.perf_counter_ns()
    result=backend.create_completion(prompt=ids[:],max_tokens=reserve,**SETTINGS)
    elapsed=time.perf_counter_ns()-t
    usage=result["usage"];choices=result["choices"]
    if (type(usage["prompt_tokens"]) is not int or usage["prompt_tokens"]!=len(ids)
        or type(usage["completion_tokens"]) is not int or not 0<=usage["completion_tokens"]<=reserve
        or type(usage["total_tokens"]) is not int or usage["total_tokens"]!=len(ids)+usage["completion_tokens"]
        or backend.n_tokens<len(ids) or backend.n_tokens>context
        or list(backend.input_ids[:len(ids)])!=ids):
        raise RuntimeError("runtime token accounting mismatch")
    if type(choices) is not list or len(choices)!=1:raise RuntimeError("completion shape")
    text=choices[0]["text"];finish=choices[0]["finish_reason"]
    if type(text) is not str:raise RuntimeError("completion text type")
    raw=text.encode("utf-8")
    out=dict(prompt_tokens=len(ids),completion_tokens=usage["completion_tokens"],
        elapsed_ns=elapsed,finish_reason=finish,raw_sha256=sha(raw),raw_bytes=len(raw),
        prompt_prefix_observed=True,raw_text=text if len(raw)<=MAX_RESPONSE else None,
        response=None,status="INVALID_RESPONSE")
    if len(raw)>MAX_RESPONSE:out["status"]="RESPONSE_TOO_LARGE";return out
    if finish!="stop":out["status"]="NON_STOP_COMPLETION";return out
    try:out["response"]=check_response(raw,rows,p["paths"])
    except (ValueError,TypeError,KeyError,RecursionError):return out
    out["status"]="VALID_RESPONSE_PENDING_REVIEW"
    return out

def run_arms(backend,rows,inputs,measurements,profile,order):
    if set(inputs)!=set(ARMS) or set(measurements)!=set(ARMS) or len(order)!=4 or set(order)!=set(ARMS):
        raise ValueError("arm coverage")
    if any(not m["capacity"]["arithmetic_fits"] for m in measurements.values()):
        return {a:dict(status="HELD_ALL_ARM_CAPACITY",response=None) for a in order}
    results={}
    fatal=False
    for a in order:
        if fatal:
            results[a]=dict(status="NOT_RUN_AFTER_RUNTIME_FAILURE",response=None);continue
        try:results[a]=generate_one(backend,inputs[a],measurements[a],profile,rows)
        except Exception as exc:
            # No automatic retries, no raw exception text/path in reviewer packet.
            results[a]=dict(status="RUNTIME_FAILURE",error_type=type(exc).__name__,response=None)
            fatal=True
    return results

def split_review(task,inputs,measurements,results,key):
    if type(key) is not bytes or len(key)<32:raise ValueError("private run key required")
    packet=[];mapping=[]
    for a in ARMS:
        p=inputs[a];m=measurements[a];r=results[a]
        bid=blind_id(key,task["id"],a)
        packet.append(dict(blind_id=bid,task_id=task["id"],prompt=task["prompt"],
            response=r["response"],status="READY_FOR_REVIEW" if r["response"] is not None else "NO_VALID_RESPONSE"))
        mapping.append(dict(blind_id=bid,arm=a,messages_sha256=p["messages_sha256"],
            payload_sha256=p["payload_sha256"],token_ids_sha256=m["token_ids_sha256"],
            response_sha256=sha(canonical(r["response"])) if r["response"] is not None else None,
            result=r))
    if len({x["blind_id"] for x in packet})!=4:raise RuntimeError("blind ID collision")
    return sorted(packet,key=lambda x:x["blind_id"]),mapping

def write_new(path,value):
    with path.open("xb") as f:f.write(canonical(value)+b"\n")

def local_run(rows,model_path,digest,version,capacity,reserve,task_id,out,gpu_layers,approval):
    if approval!=APPROVAL:raise ValueError("explicit public pilot approval required")
    digest_field(digest);bounded(capacity,512,MAX_CONTEXT);bounded(reserve,1,8192)
    if reserve>=capacity or type(gpu_layers) is not int or not -1<=gpu_layers<=256:
        raise ValueError("runtime bounds")
    if importlib.metadata.version("llama-cpp-python")!=version or model_hash(model_path)!=digest:
        raise ValueError("model/runtime identity mismatch")
    inputs=chosen_inputs(rows,task_id)
    task=next(t for t in json.loads(PROTOCOL.read_bytes())["pilot_tasks"] if t["id"]==task_id)
    # New local directory, no overwrite. POSIX mode is not a Windows ACL.
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    private=out/"operator-only";private.mkdir(mode=0o700)
    review=out/"reviewer";review.mkdir(mode=0o700)
    from llama_cpp import Llama
    profile=dict(model_digest=digest,tokenizer_digest=digest,template_digest=sha(RENDERER),
        effective_context=capacity,output_reserve=reserve)
    key=secrets.token_bytes(32)
    order=list(ARMS);secrets.SystemRandom().shuffle(order)
    write_new(private/"run-start.json",dict(source_commit=PIN,source_tree=TREE,
        task_id=task_id,profile=profile,version=version,settings=SETTINGS,order=order,
        gpu_layers=gpu_layers,private_run_key=key.hex()))
    vocab=Llama(model_path=str(model_path),vocab_only=True,n_ctx=512,n_gpu_layers=0,verbose=False)
    try:
        arch,trained=train_context(vocab)
        if capacity>trained:raise ValueError("capacity exceeds declared training context")
        measurements=measure_all(vocab,inputs,profile)
    finally:vocab.close()
    write_new(private/"measurements.json",measurements)
    if any(not m["capacity"]["arithmetic_fits"] for m in measurements.values()):
        results={a:dict(status="HELD_ALL_ARM_CAPACITY",response=None) for a in order}
    else:
        if model_hash(model_path)!=digest:raise ValueError("model changed")
        runtime=Llama(model_path=str(model_path),vocab_only=False,n_ctx=capacity,n_batch=128,
            n_gpu_layers=gpu_layers,verbose=False)
        try:
            if train_context(runtime)!=(arch,trained):raise ValueError("model metadata drift")
            results=run_arms(runtime,rows,inputs,measurements,profile,order)
        finally:runtime.close()
    if model_hash(model_path)!=digest:raise ValueError("model changed; no reviewer release")
    packets,mapping=split_review(task,inputs,measurements,results,key)
    write_new(private/"mapping.json",dict(task_id=task_id,order=order,entries=mapping))
    write_new(review/"packet.json",dict(schema="phi369.anc.harbor.public-pilot-review.v1",
        packets=packets,model_quality_measured=False))
    summary=dict(schema="phi369.anc.harbor.local-pilot.p2d.v1",source_commit=PIN,task_id=task_id,
        cases=4,valid_responses=sum(r["response"] is not None for r in results.values()),
        all_arm_capacity_arithmetic_passed=all(m["capacity"]["arithmetic_fits"] for m in measurements.values()),
        statuses={a:r["status"] for a,r in results.items()},
        local_syntax_not_musehub=True,raw_renderer_not_chat_template=True,
        human_quality_measured=False,confirmatory_results=False,joint_protocol_approved=False,
        publication_approved=False)
    write_new(private/"summary.json",summary)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--model",type=Path,required=True)
    p.add_argument("--sha256",required=True);p.add_argument("--llama-version",required=True)
    p.add_argument("--context",type=int,required=True);p.add_argument("--reserve",type=int,default=2048)
    p.add_argument("--gpu-layers",type=int,default=0);p.add_argument("--task",choices=[f"P{i:02}" for i in range(1,7)],required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--approval",choices=[APPROVAL],required=True)
    a=p.parse_args()
    print(json.dumps(local_run(inventory(a.repo),a.model,a.sha256,a.llama_version,a.context,
        a.reserve,a.task,a.out,a.gpu_layers,a.approval),sort_keys=True,indent=2))

if __name__=="__main__":main()
