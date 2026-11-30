"""R9 offline integrity check and deterministic R8 replay check.
Archive digests are observed local downloads, not a signed attestation.
No remote fetch, extraction, dispatch, or live authorization.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

MANIFEST=Path(__file__).resolve().parents[1]/"docs/evidence/harbor-semantic-r9.json"
MANIFEST_SHA=None
MAX_ARCHIVE=1024*1024
MAX_REPORT=512*1024
def sha(b):return hashlib.sha256(b).hexdigest()

def manifest():
    v=json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (v["schema"]!="phi369.anc.harbor-evidence-r9.v1" or
        v["repository"]!="MichaelWave369/ANC" or v["scanner_source_commit"] is not None or
        v["source_revision_match_verified"] is not False or v["live_interoperability_verified"] is not False):
        raise ValueError("manifest scope")
    stages=v["stages"]
    if [r["stage"] for r in stages]!=list(range(1,9)) or [r["pr"] for r in stages]!=list(range(60,68)):
        raise ValueError("stage sequence")
    for r in stages:
        for k in ("tested_commit","merge_commit","tree"):
            if not re.fullmatch("[0-9a-f]{40}",r[k]):raise ValueError("git identity")
        for k in ("report_sha256","archive_sha256"):
            if not re.fullmatch("[0-9a-f]{64}",r[k]):raise ValueError("digest")
    if len({r["artifact_id"] for r in stages})!=8:raise ValueError("duplicate artifact")
    return v

def bounded_file(path,limit):
    if path.is_symlink() or not path.is_file():raise ValueError("regular input required")
    with path.open("rb") as f:b=f.read(limit+1)
    if not 1<=len(b)<=limit:raise ValueError("input size")
    return b

def verify_archive(raw,row):
    if type(raw) is not bytes or not 1<=len(raw)<=MAX_ARCHIVE or sha(raw)!=row["archive_sha256"]:
        raise ValueError("archive integrity")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        info=z.infolist();names=[x.filename for x in info]
        allowed={"report.json","commit.txt","phistream-commit.txt","python-dependencies.txt",
                 "phimemory9-commit.txt","phicloud-commit.txt","agentora-commit.txt","phios-commit.txt"}
        if len(names)!=len(set(names)) or not {"report.json","commit.txt"}<=set(names) or set(names)-allowed:
            raise ValueError("archive member contract")
        if any(i.file_size>MAX_REPORT or i.is_dir() or i.flag_bits&1 for i in info):
            raise ValueError("member size or type")
        report=z.read("report.json")
        if sha(report)!=row["report_sha256"] or z.read("commit.txt").decode("ascii").strip()!=row["tested_commit"]:
            raise ValueError("report integrity or tested commit")
        v=json.loads(report)
        if v["schema"]!=row["report_schema"]:raise ValueError("report schema")
        return v

def check_tree(repo,row):
    def tree(commit):
        return subprocess.check_output(["git","-C",str(repo),"rev-parse",commit+"^{tree}"],timeout=15).decode().strip()
    if tree(row["merge_commit"])!=row["tree"]:raise ValueError("merge tree drift")
    # Historical synthetic PR-merge objects may not be retained by clone.
    # Compare if available, otherwise report unavailable, never claim checked.
    p=subprocess.run(["git","-C",str(repo),"cat-file","-e",row["tested_commit"]+"^{commit}"],capture_output=True,timeout=15)
    if p.returncode:return False
    if tree(row["tested_commit"])!=row["tree"]:raise ValueError("tested tree drift")
    return True

def verify_replay(raw,row):
    if sha(raw)!=row["report_sha256"]:raise ValueError("R8 deterministic replay mismatch")
    v=json.loads(raw)
    if v["schema"]!=row["report_schema"] or v["admitted_metadata_reads"]!=12 or v["denials_passed"]!=180:
        raise ValueError("R8 replay counts")
    if any(v[k] is not False for k in ("execution_authorized","dispatch_authorized","merge_authorized","live_runtime_integration","source_content_emitted")):
        raise ValueError("R8 scope")
    return v

def audit(directory,repo=None):
    m=manifest();reports=[];results=[]
    for r in m["stages"]:
        p=directory/f"github-actions-artifact-{r['artifact_id']}.zip"
        v=verify_archive(bounded_file(p,MAX_ARCHIVE),r)
        reports.append(v)
        results.append(dict(stage=r["stage"],archive_integrity=True,
            report_integrity=True,tested_commit_record_matches=True,
            tested_tree_rechecked=check_tree(repo,r) if repo is not None else False))
    r1,r2,r3,r4,r5,r6,r7,r8=reports
    pins=m["stages"]
    if (r5["r4_report_sha256"]!=pins[3]["report_sha256"] or
        r6["r4_report_sha256"]!=pins[3]["report_sha256"] or
        r6["r5_report_sha256"]!=pins[4]["report_sha256"] or
        r7["r6_report_sha256"]!=pins[5]["report_sha256"] or
        r8["historical_r7_report_sha256"]!=pins[6]["report_sha256"]):
        raise ValueError("historical digest linkage")
    if r1["source_commit"]!=m["source_commit"] or any(v.get("comparison_source_commit")!=m["source_commit"] for v in (r2,r3,r4,r7)):
        raise ValueError("comparison source linkage")
    if r2["graph"]["graph_sha256"]!=r3["graph_sha256"] or r3["graph_sha256"]!=r4["graph_sha256"]:
        raise ValueError("graph linkage")
    if any(v.get("scanner_source_commit") is not None or v.get("source_revision_match_verified") is not False for v in reports[1:]):
        raise ValueError("scanner provenance scope")
    if any(v.get("execution_authorized") is not False for v in reports):
        raise ValueError("authority scope")
    if (r4["staging_trials"],r4["tokenization_trials"],r5["checks_passed"],r6["placement_trials"],
        len(r7["cases"]),len(r7["controls"]),r8["admitted_metadata_reads"],r8["denials_passed"])!=(132,66,54,288,12,12,12,180):
        raise ValueError("stage count mismatch")
    return dict(schema="phi369.anc.harbor-r9-audit.v1",archives=results,
        historical_report_links_verified=True,live_github_authentication_performed=False,
        live_interoperability_verified=False,scanner_source_commit=None,
        execution_authorized=False,merge_authorized=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archives",type=Path)
    p.add_argument("--repo",type=Path)
    p.add_argument("--replay",type=Path)
    a=p.parse_args()
    if a.archives is not None:
        print(json.dumps(audit(a.archives,a.repo),sort_keys=True,indent=2))
    elif a.replay is not None:
        m=manifest()
        if a.repo is not None:
            for r in m["stages"]:check_tree(a.repo,r)
        verify_replay(bounded_file(a.replay,MAX_REPORT),m["stages"][-1])
        print(json.dumps(dict(schema="phi369.anc.harbor-r9-replay.v1",
            r8_exact_report_reproduced=True,original_archives_checked=False,
            live_interoperability_verified=False,execution_authorized=False),sort_keys=True,indent=2))
    else:p.error("provide --archives or --replay")

if __name__=="__main__":main()
