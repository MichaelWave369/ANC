"""S2: controlled full/projected latency and externally sampled Linux RSS.

Timing and memory experiments are separate. No performance gate or automatic
backend choice. RSS is sampled current resident pages, not allocation volume.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import select
import statistics
import subprocess
import sys
import time
from pathlib import Path

from anc.integrations import economic_backend_r7c as api
from anc.integrations.economic_projection_s1 import analyze_projection
from validation.economic_mesh_p3 import fixture
from validation.rust_benchmark_r9a import canonical, digest, SCALES, SEED

MODES=("full","1","9","27")
BACKENDS=("python","rust")
ARMS=tuple((b,m) for b in BACKENDS for m in MODES)
TIMING_REPETITIONS=8
MEMORY_REPETITIONS=3
POLL_SECONDS=0.002

def verify_native():
    import _anc_native as native
    assert native.DEBUG_ASSERTIONS is False
    assert inspect.isbuiltin(native.analyze_snapshot)
    assert inspect.isbuiltin(native.analyze_projection)
    assert native.PROJECTION_API_VERSION=="phi369.anc.python.s1.v1"

def selection(mode):
    # Nested deterministic selections, independent of observed events.
    q=("root",)+tuple(f"root/{i}" for i in range(1,9))+tuple(
        f"root/{i}/{j}" for i in range(1,3) for j in range(1,10))
    return q[:int(mode)]

def call(wire,ctx,backend,mode):
    if mode=="full":
        return api.analyze_snapshot(wire,context=ctx,backend=backend)
    return analyze_projection(wire,context=ctx,prefixes=selection(mode),backend=backend)

def reference(wire,ctx):
    full=call(wire,ctx,"python","full")
    result={"full":full}
    for mode in MODES[1:]:
        q=sorted(selection(mode))
        result[mode]=dict(schema="phi369.anc.snapshot.projection.s1.v1",
            snapshot_digest=full["digest"],requested_prefixes=q,
            prefixes={k:full["prefixes"][k] for k in q},projection_complete=False,
            authority_granted=False,evidence_verified=False,real_funds=False)
    return result

def timed(wire,ctx,expected):
    samples={arm:[] for arm in ARMS}
    for arm in ARMS:
        for _ in range(2):
            assert call(wire,ctx,*arm)==expected[arm[1]]
    # Rotate all eight arms through all eight positions once.
    for i in range(TIMING_REPETITIONS):
        for arm in ARMS[i:]+ARMS[:i]:
            wall=time.perf_counter_ns()
            cpu=time.process_time_ns()
            actual=call(wire,ctx,*arm)
            cpu_elapsed=time.process_time_ns()-cpu
            wall_elapsed=time.perf_counter_ns()-wall
            assert actual==expected[arm[1]]
            samples[arm].append(dict(wall_ns=wall_elapsed,cpu_ns=cpu_elapsed))
            del actual
    return samples

def rss(pid):
    # Linux statm resident pages are approximate; sample the live child,
    # not the parent or a process-lifetime high-water mark.
    fields=Path(f"/proc/{pid}/statm").read_text().split()
    return int(fields[1])*os.sysconf("SC_PAGE_SIZE")

def read_line(pipe,deadline):
    while True:
        remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError("memory child response timed out")
        if select.select([pipe],[],[],remaining)[0]:
            line=pipe.readline()
            if not line:raise RuntimeError("memory child exited")
            return line.rstrip(b"\r\n")

def child(scoped,count,backend,mode):
    if backend=="rust":verify_native()
    wire,ctx=fixture(SEED,scoped=scoped,count=count)
    print("READY",flush=True)
    if sys.stdin.readline().strip()!="GO":raise RuntimeError("expected GO")
    value=call(wire,ctx,backend,mode)
    # Hold output until parent has taken the retained-RSS sample.
    # Hashing/JSON serialization is deliberately after the measured interval.
    print("DONE",flush=True)
    if sys.stdin.readline().strip()!="HASH":raise RuntimeError("expected HASH")
    print(digest(value),flush=True)

def memory(scoped,count,backend,mode,expected_hash):
    command=[sys.executable,"-m","validation.projection_efficiency_s2",
             "--child",backend,mode,str(scoped),str(count)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          bufsize=0)
    try:
        deadline=time.monotonic()+60
        assert read_line(proc.stdout,deadline)==b"READY"
        baseline=rss(proc.pid)
        assert baseline>0
        observed=[baseline]
        stamps=[time.monotonic_ns()]
        proc.stdin.write(b"GO\n");proc.stdin.flush()
        while True:
            if time.monotonic()>=deadline:raise TimeoutError("memory sample timed out")
            ready=select.select([proc.stdout],[],[],POLL_SECONDS)[0]
            observed.append(rss(proc.pid));stamps.append(time.monotonic_ns())
            if ready:
                assert read_line(proc.stdout,deadline)==b"DONE"
                break
        retained=rss(proc.pid)
        observed.append(retained);stamps.append(time.monotonic_ns())
        proc.stdin.write(b"HASH\n");proc.stdin.flush()
        actual_hash=read_line(proc.stdout,deadline).decode("ascii")
        assert actual_hash==expected_hash
        assert proc.wait(timeout=10)==0
        return dict(baseline_rss_bytes=baseline,retained_rss_bytes=retained,
            observed_peak_rss_bytes=max(observed),
            observed_peak_increase_bytes=max(observed)-baseline,
            retained_change_bytes=retained-baseline,sample_count=len(observed),
            max_sample_gap_ns=max(b-a for a,b in zip(stamps,stamps[1:])),
            report_sha256=actual_hash)
    finally:
        if proc.poll() is None:proc.kill()
        proc.wait()
        proc.stdin.close();proc.stdout.close()

def run():
    if not sys.platform.startswith("linux"):raise RuntimeError("RSS study requires Linux")
    verify_native()
    rows=[]
    for scoped,count in SCALES:
        wire,ctx=fixture(SEED,scoped=scoped,count=count)
        expected=reference(wire,ctx)
        hashes={mode:digest(value) for mode,value in expected.items()}
        sizes={mode:len(canonical(value)) for mode,value in expected.items()}
        samples=timed(wire,ctx,expected)
        memory_samples={arm:[] for arm in ARMS}
        for i in range(MEMORY_REPETITIONS):
            order=ARMS if i%2==0 else tuple(reversed(ARMS))
            for backend,mode in order:
                memory_samples[(backend,mode)].append(memory(scoped,count,backend,mode,hashes[mode]))
        for backend,mode in ARMS:
            t=samples[(backend,mode)];m=memory_samples[(backend,mode)]
            rows.append(dict(scoped=scoped,events=count,backend=backend,mode=mode,
                report_sha256=hashes[mode],canonical_report_bytes=sizes[mode],
                timing_samples=t,timing_median_ns={k:statistics.median(s[k] for s in t) for k in t[0]},
                memory_samples=m,memory_medians={k:statistics.median(s[k] for s in m)
                    for k in m[0] if k!="report_sha256"}))
    return dict(schema="phi369.anc.projection.efficiency.s2.v1",seed=SEED,
        python=sys.version.split()[0],platform=platform.platform(),machine=platform.machine(),
        logical_cpus=os.cpu_count(),timing_repetitions=TIMING_REPETITIONS,
        memory_repetitions=MEMORY_REPETITIONS,requested_poll_seconds=POLL_SECONDS,
        timed_calls=sum(len(r["timing_samples"]) for r in rows),
        memory_processes=sum(len(r["memory_samples"]) for r in rows),rows=rows,
        authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--child",nargs=4,metavar=("BACKEND","MODE","SCOPED","EVENTS"))
    a=p.parse_args()
    if a.child:
        b,m,s,c=a.child
        if (b,m) not in ARMS or (int(s),int(c)) not in SCALES:p.error("invalid study arm")
        child(int(s),int(c),b,m)
    else:print(json.dumps(run(),sort_keys=True,indent=2))
