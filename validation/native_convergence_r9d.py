"""Offline R9d evidence index and deterministic report reproduction.

Historical artifact verification is optional and requires caller-provided ZIPs.
This does not verify GitHub signatures, publisher identity, or payment evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import zipfile
from pathlib import Path

from anc.integrations import economic_backend_r7c as api
from validation.economic_mesh_p3 import fixture
from validation.rust_benchmark_r9a import digest

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/"docs"/"evidence"/"native-convergence-r9d.json"

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def verify_artifacts(index, folder):
    reports={}
    for entry in index["artifacts"]:
        path=folder/("github-actions-artifact-"+str(entry["artifact_id"])+".zip")
        with zipfile.ZipFile(path) as archive:
            info=archive.getinfo(entry["report_path"])
            require(info.file_size<=1024*1024,"report exceeds bound")
            raw=archive.read(info)
        require(sha(raw)==entry["report_sha256"],"artifact report hash mismatch: "+entry["stage"])
        reports[entry["stage"]]=json.loads(raw)
    expected=index["comparisons"]
    for stage,field in (("r9a-windows","summary"),("r9a-ubuntu","summary"),
                        ("r9b","rows"),("r9c","comparisons")):
        rows=[{k:r[k] for k in ("events","operation","report_sha256")}
              for r in reports[stage][field]]
        require(rows==expected,"historical report disagreement: "+stage)
    require(reports["r9c"]["source_pin"]==index["anc_baseline"]["commit"],"ANC source pin mismatch")
    require(reports["r9c"]["rejected"]==2,"rejection count mismatch")
    return len(reports)

def run(backend, artifacts=None):
    index=json.loads(INDEX.read_bytes())
    require(index["schema"]=="phi369.anc.native-convergence.evidence.v1","schema mismatch")
    require(index["seed"]==936,"fixture seed mismatch")
    require(all(index[k] is False for k in ("authority_granted","evidence_verified","real_funds")),
            "authority flag mismatch")
    for name,expected in index["locks"].items():
        actual=(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        require(sha(actual)==expected,"lock mismatch: "+name)
    rows=[]
    for scoped,count in ((9,9),(81,369),(729,4096)):
        wire,ctx=fixture(936,scoped=scoped,count=count)
        triples=tuple(itertools.islice(itertools.permutations(ctx.pockets[:6],3),27))
        for operation in ("snapshot","relations"):
            if operation=="snapshot":
                report=api.analyze_snapshot(wire,context=ctx,backend=backend)
            else:
                report=api.analyze_relations(wire,context=ctx,triples=triples,backend=backend)
            require(all(report[k] is False for k in ("authority_granted","evidence_verified","real_funds")),
                    "report authority flag mismatch")
            rows.append(dict(events=count,operation=operation,report_sha256=digest(report)))
    require(rows==index["comparisons"],"reproduced report hashes differ")
    checked=verify_artifacts(index,artifacts) if artifacts is not None else 0
    return dict(schema="phi369.anc.native-convergence.reproduction.v1",backend=backend,
                comparisons=rows,locks_checked=len(index["locks"]),historical_reports_checked=checked,
                authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=("python","rust"),required=True)
    p.add_argument("--artifacts",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.backend,a.artifacts),sort_keys=True,indent=2))
