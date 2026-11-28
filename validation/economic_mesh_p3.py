"""Independent prefix-filter oracle and deterministic P3 work-count study."""
from __future__ import annotations

import json
import random
from dataclasses import asdict
from itertools import product

from anc.integrations.economic_pocket_p2 import SCHEMA, SnapshotContext, parse_snapshot
from anc.integrations.economic_mesh_p3 import Flow, PocketAggregate, build_mesh

SEEDS = (369,693,936)
PREFIXES = ("root",)+tuple("root/"+"/".join(map(str,p))
                            for depth in (1,2,3) for p in product(range(1,10),repeat=depth))
LEAVES = tuple(p for p in PREFIXES if p.count("/") == 3)


def flat_query(data, prefix):
    """Direct scan; deliberately does not use mesh ancestor or bucket logic."""
    def inside(path):
        return path == prefix or path.startswith(prefix+"/")
    coverage = [c for c in data["coverage"] if inside(c["pocket"])]
    internal = [e for e in data["events"] if inside(e["payer"]) and inside(e["payee"])]
    incoming = [e for e in data["events"] if not inside(e["payer"]) and inside(e["payee"])]
    outgoing = [e for e in data["events"] if inside(e["payer"]) and not inside(e["payee"])]
    def flow(rows):
        known = [int(e["amount_atomic"]) for e in rows if e["amount_atomic"] is not None]
        return Flow(len(rows),len(known),len(rows)-len(known),sum(known),
                    sum(e["delivery"]=="reported_delivered" for e in rows),
                    sum(e["delivery"]=="reported_not_delivered" for e in rows),
                    sum(e["delivery"]=="unknown" for e in rows))
    cap = sum(inside(p) for p in LEAVES)
    return PocketAggregate(cap,sum(c["state"]=="reported_partial" for c in coverage),
                           sum(c["state"]=="unknown" for c in coverage),
                           cap-len(coverage),flow(internal),flow(incoming),flow(outgoing))


def fixture(seed, scoped=81, count=369):
    rng = random.Random(seed)
    leaves = sorted(rng.sample(LEAVES,scoped))
    known = leaves[:max(2,scoped*2//3)]
    coverage = [dict(pocket=p,state="reported_partial" if p in known else "unknown") for p in leaves]
    events = []
    for i in range(count):
        a,b = rng.sample(known,2)
        occurred = rng.randrange(100,200)
        events.append(dict(event_id=f"e-{i}",payer=a,payee=b,occurred_at=occurred,
                           observed_at=occurred+rng.randrange(0,11),
                           amount_atomic=None if i%9==0 else str(rng.randrange(1,1001)),
                           delivery=("reported_delivered","reported_not_delivered","unknown")[i%3],
                           source_ref=f"fixture-{seed}",source_digest="a"*64))
    wire=json.dumps(dict(schema=SCHEMA,window_start=100,window_end=200,as_of=210,
                         coverage=coverage,events=events)).encode()
    return wire,SnapshotContext(100,200,210,tuple(leaves))


def report():
    runs=[]
    for seed in SEEDS:
        wire,context=fixture(seed)
        data=parse_snapshot(wire,context=context).to_payload()
        mesh=build_mesh(wire,context=context)
        for p in PREFIXES:
            if mesh.query(p)!=flat_query(data,p):
                raise AssertionError("flat oracle mismatch: "+p)
        runs.append(dict(seed=seed,scoped_leaves=len(context.pockets),
                         allocated_nodes=len(mesh.nodes),queries=len(PREFIXES),
                         snapshot_digest=mesh.snapshot_digest,
                         coverage_visits=mesh.coverage_visits,event_visits=mesh.event_visits,
                         flat_coverage_row_checks=len(PREFIXES)*len(data["coverage"]),
                         flat_event_row_checks=3*len(PREFIXES)*len(data["events"]),
                         root=asdict(mesh.query("root")),oracle_match=True))
    return dict(schema="phi369.anc.economic-mesh.p3.report.v1",
                scope="synthetic reports only; row visits not timing or memory benchmarks",
                authority_granted=False,real_funds=False,runs=runs)


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))
