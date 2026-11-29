"""R9b: phase attribution and fresh-process Linux RSS high-water probes."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import inspect
import itertools
import json
import os
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from dataclasses import asdict

from anc.integrations import economic_backend_r7c as api
from anc.integrations.economic_pocket_p2 import SnapshotContext
from validation.economic_mesh_p3 import fixture
from validation.rust_benchmark_r9a import canonical,digest,SCALES,SEED

def native_module(install):
    sys.path.insert(0,str(install.resolve()))
    mod=importlib.import_module("_anc_native")
    path=Path(mod.__file__).resolve()
    ext=mod if path.suffix in (".pyd",".so") else importlib.import_module("_anc_native._anc_native")
    assert Path(ext.__file__).resolve().is_relative_to(install.resolve())
    assert inspect.isbuiltin(mod.analyze_snapshot) and mod.analyze_snapshot is ext.analyze_snapshot
    assert inspect.isbuiltin(mod.analyze_relations) and mod.analyze_relations is ext.analyze_relations
    assert mod.DEBUG_ASSERTIONS is False
    return mod

def rss():
    # Linux getrusage reports KiB. Process lifetime high-water, not current RSS.
    assert sys.platform.startswith("linux")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024

def child(install,backend,operation,folder):
    if backend=="rust":native_module(install)
    wire=(folder/"wire.json").read_bytes()
    c=json.loads((folder/"context.json").read_bytes())
    ctx=SnapshotContext(c["window_start"],c["window_end"],c["as_of"],tuple(c["pockets"]))
    text=(folder/"queries.txt").read_text(encoding="ascii")
    triples=tuple(tuple(t.split(",")) for t in text.splitlines())
    before=rss()
    if operation=="snapshot":value=api.analyze_snapshot(wire,context=ctx,backend=backend)
    else:value=api.analyze_relations(wire,context=ctx,triples=triples,backend=backend)
    after=rss()
    return dict(peak_before_bytes=before,peak_after_bytes=after,
        high_water_increase_bytes=after-before,report_sha256=digest(value))

def invoke(args):
    env=dict(os.environ);env.pop("PYTHONPATH",None)
    r=subprocess.run(args,capture_output=True,text=True,timeout=180,env=env,check=False)
    if r.returncode:raise RuntimeError(r.stderr or r.stdout)
    return json.loads(r.stdout)

def run(install,probe):
    mod=native_module(install)
    rows=[]
    for scoped,count in SCALES:
        wire,ctx=fixture(SEED,scoped=scoped,count=count)
        triples=tuple(itertools.islice(itertools.permutations(ctx.pockets[:6],3),27))
        queries="\n".join(",".join(t) for t in triples).encode("ascii")
        cb=api._context_bytes(ctx)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"wire.json").write_bytes(wire)
            (folder/"context.json").write_bytes(cb)
            (folder/"queries.txt").write_bytes(queries)
            for op in ("snapshot","relations"):
                if op=="snapshot":
                    expected=api.analyze_snapshot(wire,context=ctx,backend="python")
                    raw=lambda c:mod.analyze_snapshot(wire,c)
                else:
                    expected=api.analyze_relations(wire,context=ctx,triples=triples,backend="python")
                    raw=lambda c:mod.analyze_relations(wire,c,queries)
                sha=digest(expected)
                native=invoke([str(probe.resolve()),op,str(folder/"wire.json"),str(folder/"context.json"),str(folder/"queries.txt")])
                assert native["debug_assertions"] is False and native["report"]==expected
                assert len(native["samples"])==6
                del native["report"]
                samples=[]
                for _ in range(2):assert json.loads(raw(cb))==expected
                for _ in range(6):
                    t=time.perf_counter_ns();encoded=api._context_bytes(ctx)
                    encode_ns=time.perf_counter_ns()-t
                    t=time.perf_counter_ns();result=raw(encoded)
                    call_ns=time.perf_counter_ns()-t
                    t=time.perf_counter_ns();decoded=api._native_result(result)
                    decode_ns=time.perf_counter_ns()-t
                    assert decoded==expected
                    samples.append(dict(context_encode_ns=encode_ns,native_call_ns=call_ns,
                        report_decode_ns=decode_ns,report_utf8_bytes=len(result.encode("utf-8"))))
                memory={"python":[],"rust":[]}
                for i in range(3):
                    for backend in (("python","rust") if i%2==0 else ("rust","python")):
                        result=invoke([sys.executable,"-m","validation.rust_profile_r9b",
                            "--child",backend,"--operation",op,"--folder",str(folder),
                            "--install",str(install.resolve())])
                        assert result["report_sha256"]==sha
                        assert result["peak_after_bytes"]>=result["peak_before_bytes"]>0
                        memory[backend].append(result)
                def medians(samples):
                    return {k:statistics.median(s[k] for s in samples) for k in samples[0] if k.endswith("_ns") or k.endswith("_bytes")}
                rows.append(dict(scoped=scoped,events=count,operation=op,report_sha256=sha,
                    native_phases=native["samples"],native_phase_medians=medians(native["samples"]),
                    binding_phases=samples,binding_phase_medians=medians(samples),
                    memory=memory,memory_medians={k:medians(v) for k,v in memory.items()}))
    return dict(schema="phi369.anc.profile.r9b.v1",platform=sys.platform,seed=SEED,
        memory_metric="Linux process lifetime peak RSS bytes",rows=rows,
        authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--install",type=Path,required=True);p.add_argument("--probe",type=Path)
    p.add_argument("--child",choices=("python","rust"))
    p.add_argument("--operation",choices=("snapshot","relations"));p.add_argument("--folder",type=Path)
    a=p.parse_args()
    if a.child:
        if a.operation is None or a.folder is None:p.error("child requires operation and folder")
        result=child(a.install,a.child,a.operation,a.folder)
    else:
        if a.probe is None:p.error("probe required")
        result=run(a.install,a.probe)
    print(json.dumps(result,sort_keys=True,indent=2))
