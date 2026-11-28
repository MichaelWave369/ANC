"""R5c preregistered-in-code synthetic continuity comparison, no fitted parameters."""
from __future__ import annotations
import argparse
import json
import random
import subprocess
from pathlib import Path

NODES=tuple(range(1,19))
SEEDS=(103,206,309,412,515,618,721,824,927)
FAMILIES=("persistent","mixed","drift","community")
MASKS=("partial","severe")
BUDGETS=(3,6,9)
POLICIES=("fixed","random","degree","coverage","frontier","alternating","continuity")

def fixture(seed,family,mask):
    rng=random.Random(seed)
    universe=[(a,b) for a in NODES for b in NODES if a!=b]
    prior=set(rng.sample(universe,36))
    if family=="persistent":
        target=set(rng.sample(sorted(prior),27))|set(rng.sample(sorted(set(universe)-prior),9))
    elif family=="mixed":
        target=set(rng.sample(sorted(prior),18))|set(rng.sample(sorted(set(universe)-prior),18))
    elif family=="drift":target=set(rng.sample(universe,36))
    else:
        within=[(a,b) for a,b in universe if (a-1)//6==(b-1)//6]
        target=set(rng.sample(within,36))
    unavailable=set(rng.sample(list(NODES),3 if mask=="partial" else 6))
    order=list(NODES);rng.shuffle(order)
    visible={}
    for p in NODES:
        edges=sorted(e for e in target if p in e);rng.shuffle(edges)
        visible[p]=edges[:(len(edges)+1)//2] if mask=="partial" else edges[:len(edges)//3]
    return prior,target,unavailable,order,visible

def rename(f,permutation):
    prior,target,unavailable,order,visible=f
    edge=lambda e:(permutation[e[0]],permutation[e[1]])
    return ({edge(e) for e in prior},{edge(e) for e in target},
        {permutation[p] for p in unavailable},[permutation[p] for p in order],
        {permutation[p]:[edge(e) for e in es] for p,es in visible.items()})

def reference(f,budget,policy):
    prior,target,unavailable,order,visible=f
    picks=[];modes=[];states=[];available=records=0;recovered=set()
    while len(picks)<budget and records<2*budget:
        candidates=[p for p in order if p not in picks]
        state="insufficient" if len(recovered)<3 else ("high" if 2*len(recovered&prior)>=len(recovered) else "low")
        explore=(policy=="alternating" and len(picks)%2==0) or (policy=="continuity" and (len(picks)%3==0 or state!="high"))
        states.append(state);modes.append("explore" if explore else "base")
        if policy=="fixed":p=min(candidates)
        elif policy=="random" or explore:p=candidates[0]
        else:
            def score(p):
                incident={e for e in prior if p in e}
                if policy=="degree":return len(incident)
                uncovered=len(incident-recovered)
                return uncovered+(sum(p in e for e in recovered) if policy=="frontier" else 0)
            p=max(candidates,key=score)
        picks.append(p)
        if p not in unavailable:
            response=visible[p][:min(3,2*budget-records)]
            records+=len(response);available+=1;recovered.update(response)
    assert recovered<=target
    return dict(picks=picks,attempts=len(picks),available=available,records=records,recovered=len(recovered),modes=modes,states=states)

def native(binary,f):
    prior,target,unavailable,order,visible=f
    lines=[f"{k} {a} {b}" for k,edges in (("P",prior),("T",target)) for a,b in sorted(edges)]
    lines.extend(f"U {p}" for p in sorted(unavailable));lines.extend(f"R {p}" for p in order)
    lines.extend(f"V {p} {a} {b}" for p in sorted(visible) for a,b in visible[p])
    r=subprocess.run([str(binary.resolve())],input=("\n".join(lines)+"\n").encode(),
        capture_output=True,timeout=30,check=False)
    if r.returncode!=0:raise AssertionError(r.stderr.decode(errors="replace"))
    rows={}
    for line in r.stdout.decode("ascii").splitlines():
        policy,budget,picks,attempts,available,records,recovered,modes,states=line.split("\t")
        key=(policy,int(budget))
        assert key not in rows and policy in POLICIES and key[1] in BUDGETS
        actual=dict(picks=list(map(int,picks.split(","))),attempts=int(attempts),
            available=int(available),records=int(records),recovered=int(recovered),modes=modes.split(","),states=states.split(","))
        assert actual==reference(f,key[1],policy),(key,actual)
        assert actual["records"]<=2*key[1] and actual["attempts"]<=key[1]
        rows[key]=actual
    assert set(rows)=={(p,b) for p in POLICIES for b in BUDGETS}
    return rows

def run(binary):
    rows=[]
    for seed in SEEDS:
        for family in FAMILIES:
            for mask in MASKS:
                f=fixture(seed,family,mask);base=native(binary,f)
                perm=list(NODES);random.Random(seed+369).shuffle(perm)
                mapping=dict(zip(NODES,perm))
                relabeled=native(binary,rename(f,mapping))
                for (policy,budget),v in base.items():
                    w=relabeled[(policy,budget)]
                    if policy!="fixed":
                        expected={**v,"picks":[mapping[p] for p in v["picks"]]}
                        assert w==expected,(seed,family,mask,policy,budget)
                    for variant,x in (("original",v),("relabel",w)):
                        rows.append(dict(seed=seed,family=family,mask=mask,variant=variant,
                            policy=policy,budget=budget,target_edges=36,**x))
    summaries=[]
    # Relabeled controls are not independent replicates; report separately.
    for family in FAMILIES:
        for mask in MASKS:
            for budget in BUDGETS:
                for policy in POLICIES:
                    g=[r for r in rows if (r["family"],r["mask"],r["budget"],r["policy"],r["variant"])==
                        (family,mask,budget,policy,"original")]
                    summaries.append(dict(family=family,mask=mask,budget=budget,policy=policy,
                        **{k:sum(r[k] for r in g) for k in ("attempts","available","records","recovered","target_edges")}))
    return dict(schema="phi369.anc.keyhole.r5c.v1",rows=rows,summaries=summaries,
        comparisons=len(rows),authority_granted=False,real_funds=False,
        scope="synthetic partial reported edge recovery; agreement is not calibrated continuity or risk")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
