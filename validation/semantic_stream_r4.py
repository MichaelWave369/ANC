"""R4: real CPU staging and tokenizer counts of explicit source contexts.

No model execution, GPU measurement, scanner discovery or correctness oracle.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import tempfile
import time
from validation.semantic_context_r1 import inventory, measure, PIN
from validation.semantic_graph_r2 import load, MAX_BYTES
from validation.semantic_keyhole_r3 import study

STREAM_PIN="a9ca0c9c77585b8b5e01f629a718dbf41456e125"
ENCODING="cl100k_base"
TOKENIZER_VERSION="0.12.0"
MAX_PACK=4*1024*1024
REPEATS=6

def digest(raw):return hashlib.sha256(raw).hexdigest()

def pack(rows,paths):
    if type(paths) is not list or len(paths)!=len(set(paths)) or not paths:
        raise ValueError("nonempty unique path list required")
    # Explicit reversible JSONL framing. Counts refer to this exact string,
    # not raw concatenation or a chat template.
    chunks=[]
    size=0
    for p in sorted(paths):
        if p not in rows or type(rows[p]) is not bytes:raise ValueError("unknown source path")
        line=(json.dumps({"path":p,"source":rows[p].decode("utf-8")},
                         ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode("utf-8")
        size+=len(line)
        if size>MAX_PACK:raise ValueError("packed context exceeds byte cap")
        chunks.append(line)
    return b"".join(chunks)

def unpack(raw):
    result={}
    for line in raw.splitlines():
        v=json.loads(line)
        if set(v)!={"path","source"} or v["path"] in result:raise ValueError("bad frame")
        result[v["path"]]=v["source"].encode("utf-8")
    return result

def contexts(observation,rows):
    r=study(observation,rows)
    lexical=measure(rows,"fixture")["lexical"]
    cases=[dict(label="lexical",paths=[p["path"] for p in lexical["paths"]],
                graph_coverage=None,missing_reviewed_anchor_files=[]),
           dict(label="observed_full",paths=r["reference"]["selected_files"],
                graph_coverage=27,missing_reviewed_anchor_files=[])]
    for c in r["cases"]:
        if (c["experiment"]=="node_only" and c["node_budget"] in (9,18)) or (c["experiment"]=="byte_only" and c["byte_budget"]==32768):
            cases.append(dict(label=f'{c["experiment"]}:{c["node_budget"]}:{c["byte_budget"]}:{c["policy"]}',
                paths=c["selected_files"],graph_coverage=c["selected_nodes"],
                missing_reviewed_anchor_files=c["missing_reviewed_anchor_files"]))
    return r["graph_sha256"],cases

def run(observation,rows):
    import tiktoken
    from phistream.pipeline import _cpu_trial,balanced_orders
    if importlib.metadata.version("tiktoken")!=TOKENIZER_VERSION:
        raise ValueError("tokenizer version mismatch")
    enc=tiktoken.get_encoding(ENCODING)
    graph_sha,cases=contexts(observation,rows)
    results=[]
    with tempfile.TemporaryDirectory(prefix="anc-semantic-r4-") as directory:
        root=Path(directory)
        for i,c in enumerate(cases):
            pack_times=[];token_times=[]
            expected=None;ids_expected=None
            for _ in range(REPEATS):
                t=time.perf_counter_ns();raw=pack(rows,c["paths"]);pack_times.append(time.perf_counter_ns()-t)
                t=time.perf_counter_ns();ids=enc.encode_ordinary(raw.decode("utf-8"));token_times.append(time.perf_counter_ns()-t)
                if expected is None:expected,ids_expected=raw,ids
                if raw!=expected or ids!=ids_expected:raise AssertionError("nondeterministic context")
            if unpack(raw)!={p:rows[p] for p in c["paths"]}:raise AssertionError("frame roundtrip")
            if enc.decode_bytes(ids)!=raw:raise AssertionError("token roundtrip")
            path=root/f"{i}.jsonl"
            with path.open("xb") as f:f.write(raw)
            buffer=bytearray(len(raw))
            samples={"pageable":[],"reused":[]}
            for mode in ("pageable","pinned"):
                if not _cpu_trial(path,len(raw),digest(raw),mode,buffer)["checked"]:raise AssertionError("warmup")
            for order in balanced_orders(REPEATS,369):
                for mode in order:
                    r=_cpu_trial(path,len(raw),digest(raw),mode,buffer)
                    if r["checked"] is not True or r["h2d"] is not None:raise AssertionError("not CPU")
                    samples["pageable" if mode=="pageable" else "reused"].append(
                        {k:r[k] for k in ("total","read","prepare")})
            if buffer!=raw:raise AssertionError("staging corruption")
            path.unlink()
            results.append(dict(**c,source_bytes=sum(len(rows[p]) for p in c["paths"]),
                packed_bytes=len(raw),packed_sha256=digest(raw),tokens=len(ids),
                token_ids_sha256=digest(json.dumps(ids,separators=(",",":")).encode("ascii")),
                pack_ns=pack_times,tokenize_ns=token_times,
                staging_seconds=samples,
                median_staging_seconds={m:{k:statistics.median(s[k] for s in v) for k in v[0]}
                                        for m,v in samples.items()},roundtrip_equal=True))
    return dict(schema="phi369.anc.semantic-stream-r4.v1",comparison_source_commit=PIN,
        scanner_source_commit=None,source_revision_match_verified=False,graph_sha256=graph_sha,
        phistream_source_pin=STREAM_PIN,tokenizer=ENCODING,tokenizer_version=TOKENIZER_VERSION,
        context_format="sorted UTF-8 JSONL path/source frames",results=results,
        staging_trials=len(results)*REPEATS*2,tokenization_trials=len(results)*REPEATS,
        model_execution=False,gpu_execution=False,complete_dependency_recall_verified=False,
        execution_authorized=False,authorization_granted=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--observation",type=Path,required=True)
    a=p.parse_args()
    if a.observation.is_symlink() or not a.observation.is_file():raise ValueError("regular observation required")
    with a.observation.open("rb") as f:v=load(f.read(MAX_BYTES+1))
    print(json.dumps(run(v,inventory(a.repo)),sort_keys=True,indent=2))

if __name__=="__main__":main()
