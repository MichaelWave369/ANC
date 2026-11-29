"""S5a: actual ANC bytes, pinned PhiStream CPU staging, PhiNet simulation.

Generated fixtures only. No models, GPU calls, remote transfers or scheduling
effects. The PhiNet placement arm models a downstream report consumer.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import tempfile
from pathlib import Path

from anc.integrations.economic_backend_r7c import analyze_snapshot
from anc.integrations.economic_projection_s1 import analyze_projection
from validation.economic_mesh_p3 import fixture
from validation.rust_benchmark_r9a import canonical, SCALES, SEED
from phistream.pipeline import _cpu_trial, balanced_orders
from phicloud.phinet_lab import Worker, Task, simulate, verify, ceildiv

STREAM_PIN = "a9ca0c9c77585b8b5e01f629a718dbf41456e125"
CLOUD_PIN = "40cacb905af886491547774a67b473112fac328f"
MIB = 1024 * 1024
MODES = ("full", "projection")
POLICIES = ("first-fit", "compute-rate", "locality", "scarcity")
SCENARIOS = ("public", "private", "private-origin-offline")
REPEATS = 6

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def staging(path, raw):
    # Only caller-generated fixture bytes, in an exclusively owned temp dir.
    if not 1 <= len(raw) <= 4 * MIB:
        raise ValueError("report staging size outside study bound")
    with path.open("xb") as handle:
        handle.write(raw)
    expected = sha(raw)
    buffer = bytearray(len(raw))
    samples = {"pageable": [], "reused": []}
    orders = balanced_orders(REPEATS, SEED)
    for mode in ("pageable", "pinned"):
        assert _cpu_trial(path, len(raw), expected, mode, buffer)["checked"] is True
    for order in orders:
        for mode in order:
            result = _cpu_trial(path, len(raw), expected, mode, buffer)
            assert result["checked"] is True and result["h2d"] is None
            key = "pageable" if mode == "pageable" else "reused"
            samples[key].append({k:result[k] for k in ("total","read","prepare")})
    assert buffer == raw
    return dict(payload_bytes=len(raw), payload_sha256=expected, samples=samples,
        median_seconds={m:{k:statistics.median(s[k] for s in v) for k in v[0]}
                        for m,v in samples.items()},
        fixture_roundtrip_equal=True)

def placement(raw, scenario, policy):
    if scenario not in SCENARIOS:
        raise ValueError("unregistered scenario")
    # Fixed synthetic worker constraints and consumer work isolate the payload
    # variable. Rounded MiB is input to downstream consumer, NOT output cost.
    workers=(Worker("origin",4096,0,512,0,1,0,1,online=scenario!="private-origin-offline"),
             Worker("remote",4096,0,512,0,10,0,1))
    public=scenario=="public"
    task=Task("report-consumer","origin","cpu",100,128,
              payload_mib=ceildiv(len(raw),MIB),
              privacy="public" if public else "private",allow_remote=public)
    receipt=simulate(workers,(task,),policy)
    assert verify(workers,(task,),receipt)
    assert receipt["origin"]=="SIMULATED" and receipt["authority"]=="NONE"
    record=receipt["records"][0]
    if scenario=="private":
        assert record["worker"]=="origin" and receipt["summary"]["network_mib"]==0
    if scenario=="private-origin-offline":
        assert record["decision"]=="HOLD" and receipt["summary"]["placed"]==0
    assert receipt["summary"]["gpu_job_ticks"]==0
    return dict(scenario=scenario,policy=policy,payload_mib=task.payload_mib,
        decision=record["decision"],worker=record.get("worker"),summary=receipt["summary"],
        receipt_sha256=receipt["receipt_sha256"])

def run():
    rows=[]
    with tempfile.TemporaryDirectory(prefix="anc-s5a-") as temporary:
        root=Path(temporary)
        for scoped,count in SCALES:
            wire,ctx=fixture(SEED,scoped=scoped,count=count)
            full=analyze_snapshot(wire,context=ctx,backend="python")
            for requested in (1,9,27):
                q=("root",) + tuple(f"root/{i}" for i in range(1,9)) + tuple(
                    f"root/{i}/{j}" for i in range(1,3) for j in range(1,10))
                selected=q[:requested]
                projected=analyze_projection(wire,context=ctx,prefixes=selected,backend="python")
                expected={p:full["prefixes"][p] for p in selected}
                assert projected["prefixes"]==expected and projected["snapshot_digest"]==full["digest"]
                pair={}
                for mode,report in (("full",full),("projection",projected)):
                    raw=canonical(report)
                    # Same downstream selected aggregate requirement; full
                    # report contains additional data by design.
                    decoded=json.loads(raw)
                    assert {p:decoded["prefixes"][p] for p in selected}==expected
                    assert all(decoded[k] is False for k in ("authority_granted","evidence_verified","real_funds"))
                    path=root/f"{count}-{requested}-{mode}.json"
                    pair[mode]=dict(staging=staging(path,raw),
                        placements=[placement(raw,s,p) for s in SCENARIOS for p in POLICIES])
                    path.unlink()
                rows.append(dict(events=count,requested=requested,selected_sha256=sha(canonical(expected)),arms=pair))
        assert not list(root.iterdir())
    return dict(schema="phi369.anc.stream-net.s5a.v1",seed=SEED,
        phistream_source_pin=STREAM_PIN,phicloud_source_pin=CLOUD_PIN,
        rows=rows,staging_trials=len(rows)*2*2*REPEATS,
        simulated_plans=len(rows)*2*len(SCENARIOS)*len(POLICIES),
        model_execution=False,gpu_execution=False,network_execution=False,
        authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,indent=2))
