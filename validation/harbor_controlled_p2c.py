"""P2c: opt-in local GGUF token census and one-prompt prefill witness.

No download, service, chat template inference, answer generation or dispatch.
CI uses a fake backend only. The raw renderer is a candidate pilot protocol.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import time
from validation.harbor_controlled_p0 import PIN,TREE,inventory,sha
from validation.harbor_controlled_p1 import canonical
from validation.harbor_controlled_p2a import ARMS
from validation.harbor_controlled_p2b import plan,context_check,SCHEMA,digest_field,bounded

RENDERER=b"harbor-raw-json-messages-v1;canonical-json;newline;Assistant JSON response:;newline;add_bos=true;special=false"
SUFFIX=b"\nAssistant JSON response:\n"
MAX_MODEL=64*1024**3
MAX_CONTEXT=262144

def render(p):
    raw=canonical(p["messages"])
    if sha(raw)!=p["messages_sha256"]:raise ValueError("message identity mismatch")
    return raw+SUFFIX

def model_hash(path):
    if path.is_symlink() or not path.is_file() or path.suffix.lower()!=".gguf":
        raise ValueError("regular local single-file GGUF required")
    if re.search(r"-\d{5}-of-\d{5}\.gguf$",path.name,re.I):
        raise ValueError("split GGUF unsupported")
    n=path.stat().st_size
    if not 4<=n<=MAX_MODEL:raise ValueError("model file bound")
    h=hashlib.sha256();seen=0
    with path.open("rb") as f:
        if f.read(4)!=b"GGUF":raise ValueError("GGUF magic")
        f.seek(0)
        while True:
            b=f.read(1024*1024)
            if not b:break
            seen+=len(b)
            if seen>n:raise ValueError("model grew during hash")
            h.update(b)
    if seen!=n:raise ValueError("model size changed")
    return h.hexdigest()

def ids_for(backend,p):
    raw=render(p)
    ids=backend.tokenize(raw,add_bos=True,special=False)
    if type(ids) is not list or not 1<=len(ids)<=MAX_CONTEXT*16 or any(type(t) is not int or t<0 for t in ids):
        raise ValueError("invalid token sequence")
    return raw,ids

def measurement(backend,p,profile):
    raw,ids=ids_for(backend,p)
    receipt=dict(schema=SCHEMA,origin="OPERATOR_SUPPLIED",
        messages_sha256=p["messages_sha256"],model_digest=profile["model_digest"],
        tokenizer_digest=profile["tokenizer_digest"],template_digest=profile["template_digest"],
        rendered_prompt_sha256=sha(raw),model_prompt_tokens=len(ids),
        effective_context=profile["effective_context"],output_reserve=profile["output_reserve"],
        special_tokens_included=True,exact_rendered_prompt_counted=True,runtime_capacity_verified=False)
    result=context_check(p,profile,receipt)
    return dict(task_id=p["task_id"],payload_sha256=p["payload_sha256"],receipt=receipt,
        token_ids_sha256=sha(canonical(ids)),capacity=result)

def runtime_probe(backend,p,measurement_record,profile):
    raw,ids=ids_for(backend,p)
    receipt=measurement_record["receipt"]
    if (receipt["messages_sha256"]!=p["messages_sha256"] or
            receipt["rendered_prompt_sha256"]!=sha(raw) or
            receipt["model_prompt_tokens"]!=len(ids) or
            measurement_record["token_ids_sha256"]!=sha(canonical(ids))):
        raise ValueError("runtime tokenizer drift")
    context=backend.n_ctx()
    if type(context) is not int or context!=profile["effective_context"]:
        raise ValueError("allocated context differs from requested capacity")
    if len(ids)+profile["output_reserve"]>context:
        raise ValueError("context overflow; no prefill attempted")
    backend.reset()
    if backend.n_tokens!=0:raise RuntimeError("reset did not clear token count")
    start=time.perf_counter_ns()
    backend.eval(ids)
    elapsed=time.perf_counter_ns()-start
    if backend.n_tokens!=len(ids) or list(backend.input_ids[:len(ids)])!=ids:
        raise RuntimeError("prefill token identity or count mismatch")
    return dict(task_id=p["task_id"],messages_sha256=p["messages_sha256"],
        token_ids_sha256=measurement_record["token_ids_sha256"],allocated_context=context,
        prompt_tokens_evaluated=len(ids),reserved_output_tokens=profile["output_reserve"],
        prefill_elapsed_ns=elapsed,exact_prefill_observed=True,
        reserved_output_generation_verified=False,all_arms_runtime_verified=False,
        answer_generation=False)

def train_context(backend):
    meta=backend.metadata
    arch=meta.get("general.architecture")
    if type(arch) is not str or not arch:raise ValueError("GGUF architecture metadata unavailable")
    if str(meta.get("split.count","1"))!="1":raise ValueError("split GGUF unsupported")
    raw=str(meta.get(arch+".context_length",""))
    if not raw.isascii() or not raw.isdigit():raise ValueError("GGUF context metadata unavailable")
    return arch,bounded(int(raw),1,2**31-1)

def local_run(rows,model_path,expected_digest,version,capacity,reserve,probe=None,gpu_layers=0):
    # Native dependency is optional, preinstalled by operator. Never install,
    # fetch models, trust a model tag, or load from an HTTP endpoint.
    digest_field(expected_digest)
    bounded(capacity,512,MAX_CONTEXT);bounded(reserve,1,8192)
    if reserve>=capacity:raise ValueError("output reserve")
    if type(gpu_layers) is not int or not -1<=gpu_layers<=256:raise ValueError("GPU layer setting")
    if not version or importlib.metadata.version("llama-cpp-python")!=version:
        raise ValueError("installed llama-cpp-python version differs from explicit pin")
    if model_hash(model_path)!=expected_digest:raise ValueError("GGUF digest mismatch")
    from llama_cpp import Llama
    # Whole GGUF digest commits to embedded vocabulary, not an independently
    # extracted tokenizer artifact. Renderer digest is not a chat template.
    profile=dict(model_digest=expected_digest,tokenizer_digest=expected_digest,
        template_digest=sha(RENDERER),effective_context=capacity,output_reserve=reserve)
    backend=Llama(model_path=str(model_path),vocab_only=True,n_ctx=512,
        n_gpu_layers=0,verbose=False)
    records=[];chosen=None
    try:
        arch,trained=train_context(backend)
        if capacity>trained:raise ValueError("requested capacity exceeds GGUF declared training context")
        for arm,p in plan(rows):
            m=measurement(backend,p,profile)
            records.append(dict(arm=arm,**m))
            if probe==(p["task_id"],arm):chosen=(p,m)
    finally:
        backend.close()
    if len(records)!=24:raise AssertionError("pilot coverage")
    witness=None
    if probe is not None:
        if chosen is None:raise ValueError("unknown probe selection")
        p,m=chosen
        if not m["capacity"]["arithmetic_fits"]:raise ValueError("context overflow; model weights not loaded")
        if model_hash(model_path)!=expected_digest:raise ValueError("GGUF changed before probe")
        runtime=Llama(model_path=str(model_path),vocab_only=False,n_ctx=capacity,n_batch=128,
            n_gpu_layers=gpu_layers,verbose=False)
        try:
            if train_context(runtime)!=(arch,trained):raise ValueError("runtime metadata drift")
            witness=runtime_probe(runtime,p,m,profile)
            witness["arm"]=probe[1]
        finally:
            runtime.close()
    if model_hash(model_path)!=expected_digest:raise ValueError("GGUF changed during qualification")
    return dict(schema="phi369.anc.harbor.gguf-qualification.p2c.v1",source_commit=PIN,source_tree=TREE,
        model_digest=expected_digest,tokenizer_identity="whole GGUF digest",
        renderer="RAW_JSON_MESSAGES_V1_NOT_MODEL_CHAT_TEMPLATE",renderer_sha256=sha(RENDERER),
        llama_cpp_python_version=version,architecture=arch,declared_training_context=trained,
        platform_system=platform.system(),machine=platform.machine(),python=platform.python_version(),
        requested_gpu_layers=gpu_layers,profile=profile,measurements=records,
        arithmetic_fit_count=sum(r["capacity"]["arithmetic_fits"] for r in records),
        actual_local_tokenizer_counted=True,local_prefill_witness=witness,
        model_execution=bool(witness),answer_generation=False,quality_measured=False,
        actual_all_arms_runtime_fit_verified=False,musehub_scan_verified=False,
        joint_protocol_approved=False,publication_approved=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--llama-version",required=True)
    p.add_argument("--context",type=int,required=True)
    p.add_argument("--reserve",type=int,default=2048)
    p.add_argument("--gpu-layers",type=int,default=0)
    p.add_argument("--prefill",nargs=2,metavar=("TASK","ARM"))
    p.add_argument("--approve-prefill",action="store_true")
    a=p.parse_args()
    if bool(a.prefill)!=a.approve_prefill:p.error("one explicit prefill selection and approval must be supplied together")
    if a.prefill and (a.prefill[0] not in {f"P{i:02}" for i in range(1,7)} or a.prefill[1] not in ARMS):
        p.error("unknown public pilot task/arm")
    print(json.dumps(local_run(inventory(a.repo),a.model,a.sha256,a.llama_version,
        a.context,a.reserve,tuple(a.prefill) if a.prefill else None,a.gpu_layers),sort_keys=True,indent=2))

if __name__=="__main__":main()
