"""R7: offline advisory handoff to Agentora's actual verification intake.

Historical fixture clock, no live head claim, job, dispatch, or merge.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
from validation.semantic_context_r1 import inventory,measure,TARGETS,PIN
from validation.semantic_graph_r2 import load,MAX_BYTES
from validation.semantic_keyhole_r3 import study
from validation.semantic_placement_r6 import run as placement_run,R5_BINDINGS,PACKED_BYTES
from validation.semantic_memory_r5 import binding,key

AGENTORA_PIN="13b6ad71e57771ae38c6cf8d519ce55a43d51440"
REVIEW_PIN="0f7f93a8756f40c143f40432d681ae76b2b9307b"
REVIEW_TREE="68c1ee55a32cad528992d6ed44b56de79971d585"
R6_SHA="4f9a33bf427ea6f2aa69afa4cef448eb0e693cdf5eec443e0adbb13cf6421f60"
CLOCK=datetime(2026,11,30,9,45,21,tzinfo=timezone.utc)
CHECKS=("methodology","reproducible_results","negative_controls","limitations_review")
SCENARIOS=("public-remote","public-local-only","private-origin-offline","ram-exhausted")
ARMS=("lexical","observed_full","test_keyhole_9")

def sha(raw):return hashlib.sha256(raw).hexdigest()

def raw_json(v):return (json.dumps(v,sort_keys=True,indent=2)+"\n").encode("utf-8")

def request():
    # Historical laboratory timestamp, not a fresh observation or actual
    # PhiMada-generated request. Compatible with its strict intake schema.
    return dict(schema="phimada.verification-request.v0.8",owner="MichaelWave369",
        repository="MichaelWave369/ANC",repository_id=1174225102,default_branch="main",
        source_sha=REVIEW_PIN,source_observed_utc=CLOCK.isoformat(),
        prepared_utc=CLOCK.isoformat(),surface_types=["research"],
        required_checks=[dict(id=c,locally_reviewed=False) for c in CHECKS],
        operator_notes_included=False,operator_review_required=True,
        independent_verification="NOT_RUN",execution_state="NOT_DISPATCHED",
        approved_for_execution=False,merge_authorized=False,job_dispatch_authorized=False)

def intake(req,now=CLOCK):
    from fleet_r03_acceptance_intake import accept
    if req.get("source_sha")!=REVIEW_PIN or req.get("repository")!="MichaelWave369/ANC" or type(req.get("repository_id")) is not int or req["repository_id"]!=1174225102:
        raise ValueError("historical review identity mismatch")
    # R7 is research-only: prevent caller substitution of valid but different
    # Agentora surface types or timestamps.
    if raw_json(req)!=raw_json(request()):raise ValueError("historical request mismatch")
    r=accept(raw_json(req),now=now)
    if (r["state"]!="HELD_FOR_OPERATOR_REVIEW" or r["source_sha"]!=REVIEW_PIN
            or r["request_sha256"]!=sha(raw_json(req))
            or r["independent_checks_run"]!=0
            or any(r[k] is not False for k in ("digest_is_authentication","head_revalidated_by_agentora",
                     "verified_complete","operator_approved","dispatch_authorized","merge_authorized"))
            or [c["check_id"] for c in r["checks"]]!=list(CHECKS)
            or any(c["verification_state"]!="NOT_RUN" or c["lane"]!="HUMAN_OR_DEVICE_REQUIRED" or c["evidence_receipt"] is not None for c in r["checks"])):
        raise AssertionError("intake contract drift")
    return r

def guidance(observation,rows):
    r=study(observation,rows)
    anchors=set(TARGETS["fixture"][1])
    lexical=measure(rows,"fixture")["lexical"]
    nine=next(c for c in r["cases"] if c["experiment"]=="node_only" and c["node_budget"]==9 and c["policy"]=="test_keyhole")
    result={
        "lexical":dict(paths=[p["path"] for p in lexical["paths"]],omitted_observed_nodes=None),
        "observed_full":dict(paths=r["reference"]["selected_files"],omitted_observed_nodes=r["reference"]["omitted_observed_nodes"]),
        "test_keyhole_9":dict(paths=nine["selected_files"],omitted_observed_nodes=nine["omitted_observed_nodes"])}
    for arm,g in result.items():
        g["missing_reviewed_anchor_files"]=sorted(anchors-set(g["paths"]))
        g["context_use"]="PARTIAL_REVIEW_HINT_ONLY" if g["missing_reviewed_anchor_files"] or g["omitted_observed_nodes"] else "REVIEW_HINT_ONLY"
        g["test_omission_authorized"]=False
        g["full_regression_required"]=True
    return result

def advisory(arm,g,case,receipt):
    if arm not in ARMS or case["arm"]!=arm or case["contexts"]!=27 or case["policy"]!="locality" or case["scenario"] not in SCENARIOS:
        raise ValueError("unexpected placement case")
    if case["r5_binding_sha256"]!=key(binding(arm)) or case["packed_bytes_each"]!=PACKED_BYTES[arm]:
        raise ValueError("context identity mismatch")
    if receipt["state"]!="HELD_FOR_OPERATOR_REVIEW" or receipt["dispatch_authorized"] is not False or receipt["merge_authorized"] is not False:
        raise ValueError("intake not review-only")
    return dict(arm=arm,scenario=case["scenario"],context_guidance=g,
        placement_decision=case["record"]["decision"],placement_receipt_sha256=case["receipt_sha256"],
        simulated_network_mib=case["summary"]["network_mib"],
        intake_request_sha256=receipt["request_sha256"],
        disposition="HELD_PLACEMENT_AND_OPERATOR_REVIEW" if case["record"]["decision"]=="HOLD" else "HELD_OPERATOR_REVIEW",
        execution_authorized=False,dispatch_authorized=False,code_write_authorized=False,
        test_omission_authorized=False,merge_authorized=False,deployment_authorized=False)

def run(observation,rows):
    from fleet_r03_acceptance_intake import accept,IntakeHeld
    placement=placement_run()
    if sha(raw_json(placement))!=R6_SHA:
        raise ValueError("R6 historical report reproduction mismatch")
    req=request();receipt=intake(req)
    g=guidance(observation,rows)
    cases=[advisory(c["arm"],g[c["arm"]],c,receipt) for c in placement["cases"]
           if c["contexts"]==27 and c["policy"]=="locality" and c["scenario"] in SCENARIOS]
    if len(cases)!=12:raise AssertionError("case coverage")
    controls=[]
    for field,value in (("approved_for_execution",True),("job_dispatch_authorized",True),
                        ("merge_authorized",True),("independent_verification","PASSED"),
                        ("required_checks",[]),("source_sha","0"*40)):
        bad=dict(req,**{field:value})
        try:intake(bad)
        except (ValueError,IntakeHeld):controls.append("binding_"+field)
        else:raise AssertionError("altered request accepted")
        if field!="source_sha":
            try:accept(raw_json(bad),now=CLOCK)
            except IntakeHeld:controls.append("agentora_"+field)
            else:raise AssertionError("upstream accepted altered authority or checklist")
    try:intake(req,now=CLOCK+timedelta(hours=25))
    except IntakeHeld:controls.append("agentora_stale_request")
    else:raise AssertionError("expired request accepted")
    return dict(schema="phi369.anc.semantic-agentora-r7.v1",agentora_source_pin=AGENTORA_PIN,
        historical_review_source_commit=REVIEW_PIN,comparison_source_commit=PIN,
        r6_report_sha256=R6_SHA,historical_fixture_clock=CLOCK.isoformat(),
        live_head_verified=False,scanner_source_commit=None,source_revision_match_verified=False,
        request=req,intake=receipt,cases=cases,controls=controls,
        independent_human_qa_complete=False,complete_dependency_recall_verified=False,
        model_execution=False,gpu_execution=False,network_execution=False,
        execution_authorized=False,dispatch_authorized=False,merge_authorized=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--observation",type=Path,required=True)
    a=p.parse_args()
    if a.observation.is_symlink() or not a.observation.is_file():raise ValueError("regular observation required")
    with a.observation.open("rb") as f:v=load(f.read(MAX_BYTES+1))
    print(raw_json(run(v,inventory(a.repo))).decode("utf-8"),end="")

if __name__=="__main__":main()
