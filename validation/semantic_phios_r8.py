"""R8: local trusted-host advisory boundary using PhiOS AuthorityContext.

Research adapter in ANC, not a PhiOS runtime service or sandbox. Authority
and exact historical input pin originate separately from untrusted report.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from validation.semantic_context_r1 import inventory
from validation.semantic_graph_r2 import load,MAX_BYTES
from validation.semantic_agentora_r7 import run as r7_run,raw_json,ARMS,SCENARIOS

OS_PIN="60c7fa5917ba42db7eabcb49849d81843885a583"
R7_PIN="5abb6fc10bcb7483a0a53c579adc2cf3da462836"
R7_SHA="9a04352658cc731c25115775ed06ea33e7c46ba26e24488d8bfc7fc66edd75ff"
PERMISSION="anc.semantic.advisory.read"
MAX_REPORT=256*1024
SHA=re.compile(r"[0-9a-f]{64}",re.ASCII)

@dataclass(frozen=True,kw_only=True)
class AdvisoryPin:
    report_sha256:str
    def __post_init__(self):
        if type(self.report_sha256) is not str or not SHA.fullmatch(self.report_sha256):
            raise ValueError("independent lowercase SHA-256 required")

def exact_permission(arm,scenario):
    if type(arm) is not str or arm not in ARMS or type(scenario) is not str or scenario not in SCENARIOS:
        raise ValueError("unknown advisory selection")
    return f"{PERMISSION}:{arm}:{scenario}"

def sha(raw):return hashlib.sha256(raw).hexdigest()

def read_advisory(*,authority,input_pin,raw,arm,scenario):
    from phios.mandala import AuthorityContext
    if type(authority) is not AuthorityContext or not authority.allows(PERMISSION):
        raise PermissionError("base advisory permission required")
    if not authority.allows(exact_permission(arm,scenario)):
        raise PermissionError("exact arm and scenario permission required")
    if type(input_pin) is not AdvisoryPin or input_pin.report_sha256!=R7_SHA:
        raise PermissionError("independently admitted historical report required")
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_REPORT:
        raise ValueError("advisory byte bound")
    if sha(raw)!=input_pin.report_sha256:
        raise PermissionError("report differs from trusted pin")
    # Only the single independently recorded historical artifact is accepted.
    # Digest comparison precedes JSON parsing; no attacker-chosen input pin.
    report=json.loads(raw)
    if (report["schema"]!="phi369.anc.semantic-agentora-r7.v1"
            or report["intake"]["state"]!="HELD_FOR_OPERATOR_REVIEW"
            or any(report[k] is not False for k in ("live_head_verified","source_revision_match_verified",
                "independent_human_qa_complete","complete_dependency_recall_verified",
                "execution_authorized","dispatch_authorized","merge_authorized"))):
        raise ValueError("historical advisory contract mismatch")
    cases=[c for c in report["cases"] if c["arm"]==arm and c["scenario"]==scenario]
    if len(cases)!=1:raise ValueError("advisory selection not unique")
    c=cases[0];g=c["context_guidance"]
    if (any(c[k] is not False for k in ("execution_authorized","dispatch_authorized",
               "code_write_authorized","test_omission_authorized","merge_authorized","deployment_authorized"))
            or g["full_regression_required"] is not True or g["test_omission_authorized"] is not False
            or c["disposition"] not in ("HELD_OPERATOR_REVIEW","HELD_PLACEMENT_AND_OPERATOR_REVIEW")):
        raise ValueError("case is not held advisory")
    # Only bounded metadata summary; do not emit paths, source text, the
    # complete upstream report, or an executable work item.
    body=dict(schema="phi369.anc.semantic-advisory-r8.v1",historical_r7_report_sha256=input_pin.report_sha256,
        arm=arm,scenario=scenario,disposition=c["disposition"],context_use=g["context_use"],
        selected_file_count=len(g["paths"]),missing_reviewed_anchor_count=len(g["missing_reviewed_anchor_files"]),
        omitted_observed_node_count=None if g["omitted_observed_nodes"] is None else len(g["omitted_observed_nodes"]),
        placement_decision=c["placement_decision"],simulated_network_mib=c["simulated_network_mib"],
        full_regression_required=True,read_admitted=True,authority_granted=False,
        execution_authorized=False,dispatch_authorized=False,code_write_authorized=False,
        test_omission_authorized=False,merge_authorized=False,deployment_authorized=False,
        source_revision_match_verified=False,complete_dependency_recall_verified=False)
    return dict(**body,receipt_sha256=sha(raw_json(body)))

def exercise(raw):
    from phios.mandala import AuthorityContext
    pin=AdvisoryPin(report_sha256=R7_SHA)
    results=[];controls=[]
    def denied(label,fn,kind=PermissionError):
        try:fn()
        except kind:controls.append(label)
        else:raise AssertionError("expected denial: "+label)
    for arm in ARMS:
        for scenario in SCENARIOS:
            scope=exact_permission(arm,scenario)
            complete=(PERMISSION,scope)
            auth=AuthorityContext(ceiling=complete,grants=complete)
            def call(a=auth,p=pin,b=raw,x=arm,y=scenario):
                return read_advisory(authority=a,input_pin=p,raw=b,arm=x,scenario=y)
            result=call()
            if result!=call():raise AssertionError("nondeterministic advisory receipt")
            results.append(result)
            for name,ceiling,grants in (
                ("none",(),()),("ceiling_only",complete,()),("grants_only",(),complete),
                ("base_only",(PERMISSION,),(PERMISSION,)),
                ("scope_only",(scope,),(scope,)),
                ("scope_ceiling_missing",(PERMISSION,),complete),
                ("scope_grant_missing",complete,(PERMISSION,)),
                ("wildcard",(PERMISSION,PERMISSION+":*"),(PERMISSION,PERMISSION+":*")),
                ("wrong_scenario",(PERMISSION,exact_permission(arm,next(s for s in SCENARIOS if s!=scenario))),
                                  (PERMISSION,exact_permission(arm,next(s for s in SCENARIOS if s!=scenario))))):
                denied(f"{arm}:{scenario}:{name}",lambda:call(a=AuthorityContext(ceiling=ceiling,grants=grants)))
            denied(f"{arm}:{scenario}:forged_authority",lambda:call(a={"ceiling":complete,"grants":complete}))
            denied(f"{arm}:{scenario}:forged_pin",lambda:call(p={"report_sha256":R7_SHA}))
            denied(f"{arm}:{scenario}:stale_pin",lambda:call(p=AdvisoryPin(report_sha256="0"*64)))
            denied(f"{arm}:{scenario}:tampered_report",lambda:call(b=raw+b" "))
            denied(f"{arm}:{scenario}:oversize",lambda:call(b=b"x"*(MAX_REPORT+1)),ValueError)
            denied(f"{arm}:{scenario}:wrong_arm",lambda:call(x=next(x for x in ARMS if x!=arm)))
    return dict(schema="phi369.anc.semantic-phios-r8.v1",phios_source_pin=OS_PIN,
        historical_r7_merge=R7_PIN,historical_r7_report_sha256=R7_SHA,
        results=results,admitted_metadata_reads=len(results),denial_controls=controls,
        denials_passed=len(controls),scanner_source_commit=None,source_revision_match_verified=False,
        host_fixture_only=True,live_runtime_integration=False,source_content_emitted=False,
        execution_authorized=False,dispatch_authorized=False,merge_authorized=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--observation",type=Path,required=True)
    a=p.parse_args()
    if a.observation.is_symlink() or not a.observation.is_file():raise ValueError("regular observation required")
    with a.observation.open("rb") as f:v=load(f.read(MAX_BYTES+1))
    raw=raw_json(r7_run(v,inventory(a.repo)))
    if sha(raw)!=R7_SHA:raise ValueError("R7 historical report reproduction mismatch")
    print(raw_json(exercise(raw)).decode("utf-8"),end="")

if __name__=="__main__":main()
