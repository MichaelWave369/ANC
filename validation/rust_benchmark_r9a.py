"""R9a controlled application-level profile comparison (no speed gate)."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import itertools
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from anc.integrations import economic_backend_r7c as api
from validation.economic_mesh_p3 import fixture

SCALES=((9,9),(81,369),(729,4096))
PROFILES=("debug","release")
SAMPLES=6
SEED=936

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("ascii")

def digest(value):return hashlib.sha256(canonical(value)).hexdigest()

def measure(call,expected):
    start=time.perf_counter_ns()
    cpu=time.process_time_ns()
    value=call()
    elapsed_cpu=time.process_time_ns()-cpu
    elapsed=time.perf_counter_ns()-start
    # Complete output correctness, outside the timed region.
    if value!=expected:raise AssertionError("timed report differs from reference")
    return dict(wall_ns=elapsed,cpu_ns=elapsed_cpu)

def child(profile,install,block):
    install=install.resolve()
    sys.path.insert(0,str(install))
    native=importlib.import_module("_anc_native")
    origin=Path(native.__file__).resolve()
    extension=native if origin.suffix in (".so",".pyd") else importlib.import_module("_anc_native._anc_native")
    binary=Path(extension.__file__).resolve()
    assert binary.is_relative_to(install) and binary.suffix in (".pyd",".so"),binary
    assert inspect.isbuiltin(native.analyze_snapshot) and native.analyze_snapshot is extension.analyze_snapshot
    assert inspect.isbuiltin(native.analyze_relations) and native.analyze_relations is extension.analyze_relations
    assert native.DEBUG_ASSERTIONS is (profile=="debug")
    rows=[]
    for scoped,count in SCALES:
        wire,ctx=fixture(SEED,scoped=scoped,count=count)
        triples=tuple(itertools.islice(itertools.permutations(ctx.pockets[:6],3),27))
        for operation in ("snapshot","relations"):
            def call(backend):
                if operation=="snapshot":
                    return api.analyze_snapshot(wire,context=ctx,backend=backend)
                return api.analyze_relations(wire,context=ctx,triples=triples,backend=backend)
            expected=call("python")
            assert call("rust")==expected
            # Two explicit warmups per backend in addition to equality check.
            for _ in range(2):
                for backend in ("python","rust"):assert call(backend)==expected
            samples={"python":[],"rust":[]}
            for i in range(SAMPLES):
                order=("python","rust") if (i+block)%2==0 else ("rust","python")
                for backend in order:
                    samples[backend].append(measure(lambda:call(backend),expected))
            rows.append(dict(scoped=scoped,events=count,operation=operation,
                report_sha256=digest(expected),samples=samples))
    return dict(profile=profile,block=block,debug_assertions=native.DEBUG_ASSERTIONS,
        extension_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),extension_bytes=binary.stat().st_size,
        rows=rows)

def parent(debug,release):
    # Four fresh subprocesses: AB then BA, on the same CI runner.
    installs={"debug":debug,"release":release}
    results=[]
    for block,order in enumerate((PROFILES,tuple(reversed(PROFILES)))):
        for profile in order:
            command=[sys.executable,"-m","validation.rust_benchmark_r9a","--child",profile,
                "--install",str(installs[profile].resolve()),"--block",str(block)]
            env=dict(os.environ)
            env.pop("PYTHONPATH",None)
            r=subprocess.run(command,capture_output=True,text=True,timeout=300,env=env,check=False)
            if r.returncode:raise RuntimeError(r.stderr or r.stdout)
            results.append(json.loads(r.stdout))
    reference=[(r["scoped"],r["events"],r["operation"],r["report_sha256"]) for r in results[0]["rows"]]
    for run in results:
        assert [(r["scoped"],r["events"],r["operation"],r["report_sha256"]) for r in run["rows"]]==reference
    for profile in PROFILES:
        subset=[r for r in results if r["profile"]==profile]
        assert len(subset)==2 and len({r["extension_sha256"] for r in subset})==1
    assert results[0]["extension_sha256"]!=results[1]["extension_sha256"]
    summary=[]
    for i,(scoped,events,operation,sha) in enumerate(reference):
        # Retain separate paired Python baselines for each build profile.
        item=dict(scoped=scoped,events=events,operation=operation,report_sha256=sha,profiles={})
        for profile in PROFILES:
            subset=[r["rows"][i] for r in results if r["profile"]==profile]
            grouped={k:[sample for row in subset for sample in row["samples"][k]] for k in ("python","rust")}
            medians={k:{m:statistics.median(s[m] for s in v) for m in ("wall_ns","cpu_ns")}
                     for k,v in grouped.items()}
            item["profiles"][profile]=dict(samples_per_backend=len(grouped["python"]),median_ns=medians,
                wall_python_over_rust=medians["python"]["wall_ns"]/medians["rust"]["wall_ns"])
        summary.append(item)
    return dict(schema="phi369.anc.benchmark.r9a.v1",python=sys.version.split()[0],
        platform=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count(),
        seed=SEED,samples_per_block=SAMPLES,block_order=[["debug","release"],["release","debug"]],
        timed_calls=sum(len(samples) for r in results for row in r["rows"] for samples in row["samples"].values()),
        runs=results,summary=summary,authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--child",choices=PROFILES);p.add_argument("--install",type=Path)
    p.add_argument("--block",type=int,choices=(0,1))
    p.add_argument("--debug",type=Path);p.add_argument("--release",type=Path)
    a=p.parse_args()
    if a.child:
        if a.install is None or a.block is None:p.error("child requires install and block")
        result=child(a.child,a.install,a.block)
    else:
        if a.debug is None or a.release is None:p.error("both isolated installations required")
        result=parent(a.debug,a.release)
    print(json.dumps(result,sort_keys=True,indent=2))
