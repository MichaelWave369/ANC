"""Reproducible ANCHOR R9 stress traces; not a fraud benchmark on real data."""
from __future__ import annotations

import json
import random
from collections import Counter
from anc.integrations.economic_lab import Intent, Lab

SEEDS = (369, 693, 936)
COHORTS = 9
CATEGORIES = ("honest_direct", "honest_reciprocal", "collusion_equal",
              "collusion_variable", "collusion_circular", "invalid", "replay")


def trace(seed):
    """Independent cohorts prevent one pattern from contaminating another.

    Labels are synthetic scenario annotations, never inputs to the ledger.
    The reciprocal heuristic is unchanged from R3, with no threshold tuning.
    """
    rng = random.Random(seed)
    accounts, rows = {}, []
    for i in range(COHORTS):
        for category in CATEGORIES[:-2]:
            prefix = f"{i}-{category}"
            a, b, c = [prefix+"-"+x for x in ("a","b","c")]
            accounts.update({a:1000,b:1000,c:1000})
            n = rng.randint(1,20)
            if category == "honest_direct":
                flow = [(a,b,n),(a,c,n+1),(a,b,n+2),(a,c,n+3)]
            elif category == "collusion_variable":
                flow = [(a,b,n),(b,a,n+1),(a,b,n+2),(b,a,n+3)]
            elif category == "collusion_circular":
                flow = [(a,b,n),(b,c,n),(c,a,n),(a,b,n)]
            else:
                flow = [(a,b,n),(b,a,n),(a,b,n),(b,a,n)]
            for j,(payer,payee,units) in enumerate(flow):
                rows.append((category,Intent(f"{prefix}-{j}",payer,payee,units)))
        a,b,c = [f"{i}-honest_direct-{x}" for x in ("a","b","c")]
        first = next(p for label,p in rows if p.intent_id == f"{i}-honest_direct-0")
        rows.extend([
            ("invalid",Intent(f"{i}-unauth",a,b,1,authorized=False)),
            ("invalid",Intent(f"{i}-undelivered",a,b,1,delivered=False)),
            ("invalid",Intent(f"{i}-overspend",a,b,10000)),
            ("invalid",Intent(first.intent_id,a,c,first.units)),
            ("replay",first),
        ])
    return accounts,rows


def run(seed, enabled):
    initial, rows = trace(seed)
    lab = Lab(":memory:",initial)
    counts = {c:Counter() for c in CATEGORIES}
    try:
        for label, intent in rows:
            before = lab.balances()
            receipts = lab.receipt_count()
            result = lab.submit(intent,advisory=enabled)
            counts[label][result.disposition] += 1
            if result.disposition != "settled":
                if lab.balances() != before or lab.receipt_count() != receipts:
                    raise AssertionError("nonsettled operation mutated ledger")
            if not lab.conserved() or min(lab.balances().values()) < 0:
                raise AssertionError("ledger invariant violated")
        if sum(counts["invalid"].values()) != counts["invalid"]["deny"]:
            raise AssertionError("invalid request accepted")
        if sum(counts["replay"].values()) != counts["replay"]["duplicate"]:
            raise AssertionError("duplicate not recognized")
        return {
            "trace_size":len(rows), "conserved":lab.conserved(),
            "receipts":lab.receipt_count(),
            "by_category":{k:dict(sorted(v.items())) for k,v in counts.items()},
            "honest_reviewed":sum(counts[k]["review"] for k in CATEGORIES[:2]),
            "collusive_reviewed":sum(counts[k]["review"] for k in CATEGORIES[2:5]),
            "collusive_settled":sum(counts[k]["settled"] for k in CATEGORIES[2:5]),
        }
    finally:
        lab.close()


def report():
    return {
        "schema":"phi369.anc.anchor.r9.trace-report.v1",
        "scope":"constructed synthetic scenarios; no real funds or predictive accuracy claim",
        "cohorts_per_seed":COHORTS,
        "runs":[{"seed":s,"baseline":run(s,False),"heuristic":run(s,True)}
                for s in SEEDS],
    }


if __name__ == "__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))
