"""R6: measured public context sizes into actual PhiNet synthetic placement.

No dispatcher, model, network, real worker inventory or execution authority.
"""
from __future__ import annotations
import json
from validation.semantic_memory_r5 import binding, key, REPORT_SHA

CLOUD_PIN="40cacb905af886491547774a67b473112fac328f"
R5_REPORT_SHA="956bca95eeeb35ca126b59b29166f756391e10785d3b1eb1ed5f695515b36f91"
MIB=1024*1024
# Exact packed JSONL byte counts independently read from R4 CI artifact.
# R5 binds the payload digest, not its length; these lengths are R4 observations.
PACKED_BYTES={"lexical":206260,"observed_full":100152,"test_keyhole_9":15543}
R5_BINDINGS={
    "lexical":"ebb394291622b873e5bd079b00196a299f211bf13fc4bec088724a22b1a64ba7",
    "observed_full":"93ab4398d5fe0215e5c6be540a7a477b9d4325072c0130c87a508c1933a88842",
    "test_keyhole_9":"c101be4d4d2005b1faf5ce1d784cde98852c1ff3d22e28cf23585c622e1de26b",
}
BATCHES=(1,6,9,27)
SCENARIOS=("public-remote","public-local-only","private-remote-request",
           "private-origin-offline","public-origin-offline","ram-exhausted")

def payload(arm,count):
    if arm not in PACKED_BYTES or type(count) is not int or count not in BATCHES:
        raise ValueError("unknown evidence arm or batch")
    if key(binding(arm))!=R5_BINDINGS[arm]:
        raise ValueError("R5 metadata binding drift")
    n=PACKED_BYTES[arm]
    total=n*count
    return dict(arm=arm,contexts=count,packed_bytes_each=n,aggregate_bytes=total,
                aggregate_mib=(total+MIB-1)//MIB,
                individually_rounded_mib=count*((n+MIB-1)//MIB),
                r5_binding_sha256=R5_BINDINGS[arm],r4_report_sha256=REPORT_SHA,
                packed_sha256=binding(arm)["packed_sha256"])

def plan(arm,count,scenario,policy):
    from phicloud.phinet_lab import Worker,Task,simulate,verify,ceildiv
    if scenario not in SCENARIOS:raise ValueError("unknown scenario")
    p=payload(arm,count)
    if ceildiv(p["aggregate_bytes"],MIB)!=p["aggregate_mib"]:
        raise AssertionError("rounding disagreement")
    offline=scenario in ("private-origin-offline","public-origin-offline")
    private=scenario in ("private-remote-request","private-origin-offline")
    constrained=scenario=="ram-exhausted"
    capacity=512 if constrained else 4096
    workers=(Worker("origin",capacity,0,512,0,5,0,1,online=not offline),
             Worker("remote",capacity,0,512,0,10,0,1))
    # Aggregate bundle, no compression/dedup assumed. Fixed synthetic work
    # and RAM per context across arms, not a measurement of inference work.
    task=Task("context-consumer","origin","cpu",100*count,128,
              payload_mib=p["aggregate_mib"],privacy="private" if private else "public",
              allow_remote=scenario!="public-local-only")
    r=simulate(workers,(task,),policy)
    if not verify(workers,(task,),r):raise AssertionError("receipt replay mismatch")
    if r["origin"]!="SIMULATED" or r["authority"]!="NONE":raise AssertionError("authority")
    record=r["records"][0];summary=r["summary"]
    should_hold=constrained or (private and offline)
    if should_hold:
        if record["decision"]!="HOLD" or summary["placed"]!=0 or summary["network_mib"]!=0:
            raise AssertionError("required hold bypassed")
        expected={"origin":"RAM_BUDGET","remote":"RAM_BUDGET"} if constrained else {"origin":"OFFLINE","remote":"REMOTE_DENIED"}
        if record.get("denied")!=expected:raise AssertionError("hold reason mismatch")
    else:
        if record["decision"]!="SIMULATED_PLACE" or summary["placed"]!=1:
            raise AssertionError("unexpected hold")
        wid=record["worker"]
        if (private or scenario=="public-local-only") and wid!="origin":
            raise AssertionError("remote privacy or explicit permission bypass")
        if offline and wid!="remote":raise AssertionError("offline origin placement")
        w=next(w for w in workers if w.id==wid)
        expected_net=p["aggregate_mib"] if wid!="origin" else 0
        # Independently check simple one-job arithmetic rather than relying
        # only on the simulator's own replay verifier.
        expected_ticks=(100*count+w.cpu_rate-1)//w.cpu_rate+expected_net
        if record["network_mib"]!=expected_net or summary["network_mib"]!=expected_net or record["ticks"]!=expected_ticks or summary["makespan_ticks"]!=expected_ticks:
            raise AssertionError("network or duration accounting mismatch")
    if summary["gpu_job_ticks"]!=0 or summary["cold_mib"]!=0:
        raise AssertionError("unexpected GPU or weight staging")
    return dict(**p,scenario=scenario,policy=policy,record=record,summary=summary,
                receipt_sha256=r["receipt_sha256"])

def dependency_controls():
    from phicloud.phinet_lab import Worker,Task,simulate,verify,POLICIES
    workers=(Worker("origin",4096,0,512,0,5,0,1,online=False),
             Worker("remote",4096,0,512,0,10,0,1))
    tasks=(Task("a-private","origin","cpu",100,128,privacy="private",allow_remote=True),
           Task("b-dependent","origin","cpu",100,128,privacy="public",allow_remote=True,deps=("a-private",)))
    controls=[]
    for policy in POLICIES:
        r=simulate(workers,tasks,policy)
        if not verify(workers,tasks,r) or r["summary"]["placed"]!=0 or r["summary"]["network_mib"]!=0:
            raise AssertionError("held dependency escaped")
        records={x["task"]:x for x in r["records"]}
        if records["b-dependent"]["reason"]!="DEPENDENCY_HELD":
            raise AssertionError("dependency reason mismatch")
        controls.append(dict(policy=policy,passed=True,receipt_sha256=r["receipt_sha256"]))
    return controls

def run():
    from phicloud.phinet_lab import POLICIES
    cases=[plan(a,n,s,p) for a in PACKED_BYTES for n in BATCHES
           for s in SCENARIOS for p in POLICIES]
    return dict(schema="phi369.anc.semantic-placement-r6.v1",
        phicloud_source_pin=CLOUD_PIN,r4_report_sha256=REPORT_SHA,r5_report_sha256=R5_REPORT_SHA,
        cases=cases,placement_trials=len(cases),dependency_controls=dependency_controls(),
        cost_model="synthetic fixed CPU work, rounded aggregate MiB, no measured transport",
        scanner_source_commit=None,source_revision_match_verified=False,
        complete_dependency_recall_verified=False,network_execution=False,
        model_execution=False,gpu_execution=False,execution_authorized=False,
        authorization_granted=False)

if __name__=="__main__":print(json.dumps(run(),sort_keys=True,indent=2))
