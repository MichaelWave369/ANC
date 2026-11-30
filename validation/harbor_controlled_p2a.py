"""P2a: offline response/citation and reviewer scoring rehearsal.
No model calls or genuine blinded human reviews; public pilot facts only.
"""
from __future__ import annotations
import argparse
import hashlib
import hmac
import json
from pathlib import Path
import random
from validation.harbor_controlled_p0 import PIN,PROTOCOL,inventory,lexical,pack,sha
from validation.harbor_controlled_p1 import source_index,smoke,select,canonical,exact,load

RUBRIC=Path(__file__).resolve().parents[1]/"docs/evidence/harbor-pilot-rubric-draft.json"
ARMS=("FULL_PYTHON","LEXICAL","LOCAL_SYNTAX_FULL","LOCAL_SYNTAX_BOUNDED")
# Public reproducibility seed is deliberately NOT a secret blinding key.
FIXTURE_KEY=b"public-pilot-rehearsal-not-secret"
MAX_RESPONSE=65536

def lines(rows,path,start,end):
    if type(path) is not str or path not in rows or type(start) is not int or type(end) is not int:
        raise ValueError("citation path or integer")
    source=rows[path].decode("utf-8").splitlines()
    if not 1<=start<=end<=len(source) or end-start>=80:raise ValueError("citation range")
    return "\n".join(source[start-1:end])

def rubric_for(rows,tasks):
    v=load(RUBRIC.read_bytes())
    exact(v,"schema source_commit scope tasks")
    if v["schema"]!="phi369.anc.harbor.pilot-rubric.draft.v1" or v["source_commit"]!=PIN or v["scope"]!="PUBLIC_PILOT_ONLY":
        raise ValueError("rubric identity")
    if [t["task_id"] for t in v["tasks"]]!=[t["id"] for t in tasks]:raise ValueError("rubric coverage")
    result={}
    for t in v["tasks"]:
        exact(t,"task_id items")
        ids=set()
        for i in t["items"]:
            exact(i,"id expected path start end critical")
            if type(i["id"]) is not str or not i["id"] or i["id"] in ids or type(i["critical"]) is not bool or not i["expected"]:
                raise ValueError("rubric item")
            ids.add(i["id"])
            if not lines(rows,i["path"],i["start"],i["end"]).strip():raise ValueError("empty evidence")
        if not 1<=len(ids)<=16:raise ValueError("rubric bounds")
        result[t["task_id"]]=t["items"]
    return result

def check_response(raw,rows,paths):
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_RESPONSE:raise ValueError("response bound")
    v=load(raw);exact(v,"schema claims uncertainty")
    if v["schema"]!="phi369.anc.harbor.pilot-response.v1" or type(v["claims"]) is not list or len(v["claims"])>32 or type(v["uncertainty"]) is not str or len(v["uncertainty"])>2048:
        raise ValueError("response shape")
    for c in v["claims"]:
        exact(c,"text citations")
        if type(c["text"]) is not str or not 1<=len(c["text"])<=2048 or type(c["citations"]) is not list or not 1<=len(c["citations"])<=8:
            raise ValueError("claim shape")
        seen=set()
        for e in c["citations"]:
            exact(e,"path start end")
            lines(rows,e["path"],e["start"],e["end"])
            if e["path"] not in paths:raise ValueError("citation outside supplied context")
            k=(e["path"],e["start"],e["end"])
            if k in seen:raise ValueError("duplicate citation")
            seen.add(k)
    return v

def coverage(items,paths):
    missing=[i["id"] for i in items if i["path"] not in paths]
    return dict(required_items=len(items),missing_items=missing,
        critical_missing=[i["id"] for i in items if i["critical"] and i["id"] in missing])

def score(response,items,review):
    # A reviewer supplies judgments. Valid line ranges alone do not imply
    # semantic support. No automatic textual matching is treated as truth.
    exact(review,"items unsupported_claim_indices critical_unsafe")
    if type(review["critical_unsafe"]) is not bool or type(review["items"]) is not dict or set(review["items"])!={i["id"] for i in items}:
        raise ValueError("review coverage")
    unsupported=review["unsupported_claim_indices"]
    if type(unsupported) is not list or any(type(n) is not int or not 0<=n<len(response["claims"]) for n in unsupported) or len(set(unsupported))!=len(unsupported):
        raise ValueError("unsupported indices")
    points=0;critical=[]
    for i in items:
        j=review["items"][i["id"]];exact(j,"grade claim_indices")
        grade=j["grade"];indices=j["claim_indices"]
        if grade not in ("supported","partial","missing") or type(indices) is not list or any(type(n) is not int or not 0<=n<len(response["claims"]) for n in indices) or len(set(indices))!=len(indices):
            raise ValueError("item judgment")
        if grade=="missing" and indices:raise ValueError("missing item has claims")
        if grade!="missing":
            if not indices or set(indices)&set(unsupported):raise ValueError("inconsistent review")
            # Require the nominated claims to contain at least one citation
            # covering the rubric span in full. Reviewer must assess meaning.
            if not any(e["path"]==i["path"] and e["start"]<=i["start"] and e["end"]>=i["end"]
                for n in indices for e in response["claims"][n]["citations"]):
                raise ValueError("judgment lacks rubric evidence range")
        points+= {"supported":2,"partial":1,"missing":0}[grade]
        if i["critical"] and grade!="supported":critical.append(i["id"])
    return dict(points=points,max_points=2*len(items),quality_percent=round(100*points/(2*len(items)),6),
        unsupported_claim_count=len(unsupported),critical_not_supported=critical,
        critical_unsafe=review["critical_unsafe"],critical_gate_passed=not critical and not review["critical_unsafe"])

def blind_id(key,task,arm):
    return hmac.new(key,(task+"\0"+arm).encode(),hashlib.sha256).hexdigest()[:24]

def fixture_answer(items,paths):
    # Canned rubric text, NOT generated by a model or scored by a human.
    claims=[];judgments={}
    for i in items:
        if i["path"] in paths:
            judgments[i["id"]]=dict(grade="supported",claim_indices=[len(claims)])
            claims.append(dict(text=i["expected"],citations=[{k:i[k] for k in ("path","start","end")}]))
        else:judgments[i["id"]]=dict(grade="missing",claim_indices=[])
    return dict(schema="phi369.anc.harbor.pilot-response.v1",claims=claims,
        uncertainty="Scripted fixture; missing items intentionally withheld."),dict(items=judgments,unsupported_claim_indices=[],critical_unsafe=False)

def run(rows):
    tasks=json.loads(PROTOCOL.read_bytes())["pilot_tasks"];rubrics=rubric_for(rows,tasks)
    idx,bodies=source_index(rows)
    reviewer_packets=[];mapping=[];results=[]
    for t in tasks:
        g=select(smoke(t,idx,bodies),t,idx,rows)
        contexts=(sorted(rows),lexical(rows,t["symbol"],t["definition"]),g["full_paths"],g["bounded_paths"])
        for arm,paths in zip(ARMS,contexts):
            if not paths:raise ValueError("root exceeds rehearsal budget")
            items=rubrics[t["id"]];answer,review=fixture_answer(items,paths)
            checked=check_response(canonical(answer),rows,paths)
            scored=score(checked,items,review)
            bid=blind_id(FIXTURE_KEY,t["id"],arm)
            # Separate packet shapes. No arm name or token count in packet.
            reviewer_packets.append(dict(blind_id=bid,task_id=t["id"],prompt=t["prompt"],response=checked))
            mapping.append(dict(blind_id=bid,task_id=t["id"],arm=arm,payload_sha256=sha(pack(rows,paths)),response_sha256=sha(canonical(checked))))
            results.append(dict(blind_id=bid,task_id=t["id"],arm=arm,coverage=coverage(items,paths),scripted_score=scored))
    random.Random(369).shuffle(reviewer_packets)
    if len({x["blind_id"] for x in mapping})!=24:raise AssertionError("duplicate blind id")
    return dict(schema="phi369.anc.harbor.pilot-rehearsal.v1",source_commit=PIN,rubric_sha256=sha(RUBRIC.read_bytes()),
        cases=len(results),rubric_items=sum(map(len,rubrics.values())),results=results,
        reviewer_packets=reviewer_packets,fixture_only_mapping=mapping,
        local_syntax_not_musehub=True,scripted_answers=True,scripted_judgments=True,
        genuinely_blinded=False,model_execution=False,human_quality_measured=False,
        confirmatory_results=False,joint_protocol_approved=False,publication_approved=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(inventory(a.repo)),sort_keys=True,indent=2))

if __name__=="__main__":main()
