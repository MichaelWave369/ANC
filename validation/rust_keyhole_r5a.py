"""Frozen synthetic graph recovery evaluation and independent trace oracle."""
from __future__ import annotations
import argparse
import json
import random
import subprocess
from pathlib import Path

NODES=tuple(range(1,19))
SEEDS=(369,693,936)
FAMILIES=("persistent","rewired","shifted")
BUDGETS=(3,6,9)
STRATEGIES=("fixed","random","degree","keyhole")


def fixture(seed,family):
    rng=random.Random(seed)
    all_edges=[(a,b) for a in NODES for b in NODES if a!=b]
    prior=set(rng.sample(all_edges,36))
    if family=="persistent":
        kept=set(rng.sample(sorted(prior),27))
        target=kept|set(rng.sample(sorted(set(all_edges)-prior),9))
    elif family=="rewired":
        target=set(rng.sample(all_edges,36))
    elif family=="shifted":
        target={((a+5)%18+1,(b+5)%18+1) for a,b in prior}
    else:raise ValueError("unknown family")
    unavailable=set(rng.sample(list(NODES),3))
    order=list(NODES);rng.shuffle(order)
    return prior,target,unavailable,order


def reference(prior,target,unavailable,order,budget,strategy):
    picks=[];available=set();recovered=set();duplicates=0
    for _ in range(budget):
        candidates=set(NODES)-set(picks)
        if strategy=="fixed":p=min(candidates)
        elif strategy=="random":p=next(p for p in order if p in candidates)
        else:
            def score(p):
                incident={e for e in prior if p in e}
                if strategy=="degree":return len(incident)
                return sum(e not in recovered and not available.intersection(e) for e in incident)+sum(p in e for e in recovered)
            p=min(candidates,key=lambda p:(-score(p),p))
        picks.append(p)
        if p not in unavailable:
            observed={e for e in target if p in e}
            duplicates+=len(observed&recovered)
            recovered|=observed
            available.add(p)
    return dict(picks=picks,attempts=len(picks),available=len(available),
                recovered=len(recovered),duplicate_reports=duplicates)


def run(binary):
    rows=[]
    for seed in SEEDS:
        for family in FAMILIES:
            prior,target,unavailable,order=fixture(seed,family)
            lines=[f"{k} {a} {b}" for k,edges in (("P",prior),("T",target)) for a,b in sorted(edges)]
            lines.extend(f"U {a}" for a in sorted(unavailable))
            lines.extend(f"R {a}" for a in order)
            r=subprocess.run([str(binary.resolve())],input=("\n".join(lines)+"\n").encode(),
                             capture_output=True,timeout=30,check=False)
            if r.returncode!=0:raise AssertionError(r.stderr.decode(errors="replace"))
            seen=set()
            for line in r.stdout.decode("ascii").splitlines():
                strategy,budget,picks,attempts,available,recovered,duplicates=line.split("\t")
                budget=int(budget)
                if (strategy,budget) in seen or strategy not in STRATEGIES or budget not in BUDGETS:
                    raise AssertionError("unexpected native result")
                seen.add((strategy,budget))
                actual=dict(picks=list(map(int,picks.split(","))),attempts=int(attempts),
                            available=int(available),recovered=int(recovered),duplicate_reports=int(duplicates))
                expected=reference(prior,target,unavailable,order,budget,strategy)
                if actual!=expected:raise AssertionError((seed,family,strategy,budget,actual,expected))
                rows.append(dict(seed=seed,family=family,strategy=strategy,budget=budget,
                                 target_edges=len(target),**actual))
            assert seen=={(s,b) for s in STRATEGIES for b in BUDGETS}
    summaries=[]
    for family in FAMILIES:
        for budget in BUDGETS:
            for strategy in STRATEGIES:
                group=[r for r in rows if (r["family"],r["budget"],r["strategy"])==(family,budget,strategy)]
                summaries.append(dict(family=family,budget=budget,strategy=strategy,
                    recovered=sum(r["recovered"] for r in group),
                    target_edges=sum(r["target_edges"] for r in group),
                    available=sum(r["available"] for r in group),
                    attempted=sum(r["attempts"] for r in group)))
    return dict(schema="phi369.anc.keyhole.r5a.v1",scope="synthetic directed edge recovery",
                rows=rows,summaries=summaries,authority_granted=False,real_funds=False,
                observation_cost="one attempted pocket, not equal bytes or compute",
                prior_assumption="same fixed prior given to all methods; no target given to selector",
                abstention="unavailable consumes budget and contributes no recovered edges")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--binary",type=Path,required=True)
    print(json.dumps(run(p.parse_args().binary),sort_keys=True,indent=2))
