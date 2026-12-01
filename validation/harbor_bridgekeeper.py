"""Review-only binding of normalized external scanner claims to a local snapshot.

This is an ANC draft contract, not a GitPorch or MuseHub API client.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from validation.harbor_clean_baseline import PIN, TREE, inventory
from validation.harbor_clean_pilot import receipts_for, tasks_for
from validation.harbor_clean_snapshot import snapshot, verify
from validation.harbor_controlled_p0 import sha
from validation.harbor_controlled_p1 import (
    LABEL, MAX_EDGES, MAX_RECEIPT, exact, load, source_index, validate,
)

SCHEMA = "phi369.anc.harbor.snapshot-scan-receipt.draft.v1"

def expected_mapping(rows):
    return [dict(path=p, bytes=len(b), sha256=sha(b)) for p, b in sorted(rows.items())]

def bounded_read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular local receipt required")
    with path.open("rb") as stream:
        raw = stream.read(MAX_RECEIPT + 1)
    if not 1 <= len(raw) <= MAX_RECEIPT:
        raise ValueError("receipt size")
    return raw

def inspect_claim(rows, archive_sha256, receipt_raw, graph_raw):
    receipt, batch = load(receipt_raw), load(graph_raw)
    exact(receipt, "schema source_commit source_tree archive_sha256 scanner_name scanner_version "
                   "scanner_root files graph_batch_sha256 excluded_relationships")
    if (receipt["schema"] != SCHEMA or receipt["source_commit"] != PIN
            or receipt["source_tree"] != TREE or receipt["archive_sha256"] != archive_sha256
            or receipt["scanner_root"] != "source"
            or receipt["graph_batch_sha256"] != sha(graph_raw)):
        raise ValueError("snapshot or batch identity mismatch")
    for key in ("scanner_name", "scanner_version"):
        if type(receipt[key]) is not str or not LABEL.fullmatch(receipt[key]):
            raise ValueError("scanner identity claim")
    files = receipt["files"]
    if type(files) is not list or len(files) != len(rows):
        raise ValueError("scanner scope count")
    for item in files:
        exact(item, "path bytes sha256")
        if type(item["path"]) is not str or type(item["bytes"]) is not int or type(item["sha256"]) is not str:
            raise ValueError("scanner file identity type")
    if files != expected_mapping(rows):
        raise ValueError("scanner scope or file identity mismatch")
    tasks = tasks_for()
    exclusions = receipt["excluded_relationships"]
    if type(exclusions) is not list or len(exclusions) > MAX_EDGES:
        raise ValueError("excluded relationship bound")
    task_ids = {t["id"] for t in tasks}
    excluded_counts = {t["id"]: 0 for t in tasks}
    seen = set()
    for item in exclusions:
        exact(item, "task_id relationship reason")
        if (type(item["task_id"]) is not str or item["task_id"] not in task_ids
                or any(type(item[k]) is not str or not 1 <= len(item[k]) <= 512
                       or not item[k].strip() for k in ("relationship", "reason"))):
            raise ValueError("excluded relationship claim")
        key = (item["task_id"], item["relationship"])
        if key in seen:
            raise ValueError("duplicate excluded relationship")
        seen.add(key)
        excluded_counts[item["task_id"]] += 1
    idx, _ = source_index(rows)
    summaries = []
    for task, graph in zip(tasks, receipts_for(batch, tasks)):
        if (graph["origin"] != "EXTERNAL_OPERATOR_SUPPLIED"
                or graph["scanner_version"] != receipt["scanner_version"]):
            raise ValueError("graph scanner claim mismatch")
        nodes, _, _ = validate(graph, task, idx, source_commit=PIN, source_tree=TREE)
        summaries.append(dict(task_id=task["id"], nodes=len(nodes), edges=len(graph["edges"]),
            unresolved_claims=len(graph["unresolved"]), truncated_claim=graph["truncated"],
            excluded_relationship_claims=excluded_counts[task["id"]]))
    return dict(schema="phi369.anc.harbor.snapshot-scan-review.v1",
        source_commit=PIN, source_tree=TREE, archive_sha256=archive_sha256,
        receipt_sha256=sha(receipt_raw), graph_batch_sha256=sha(graph_raw),
        scanner_name_claim=receipt["scanner_name"], scanner_version_claim=receipt["scanner_version"],
        claimed_scope_matches_local_corpus=True, normalized_graph_metadata_checked=True,
        source_files=len(rows), source_bytes=sum(map(len, rows.values())),
        task_summaries=summaries, disposition="HELD_INDEPENDENT_PROVENANCE_REVIEW",
        external_import_verified=False, scanner_provenance_verified=False,
        edge_bindings_verified=False, completeness_verified=False,
        rights_review_complete=False, model_execution=False, quality_measured=False,
        joint_protocol_approved=False, publication_approved=False)

def run(root, archive, receipt, graph):
    canonical, _ = snapshot(root)
    digest = verify(archive, canonical)
    rows, _, _ = inventory(root)
    report = inspect_claim(rows, digest, bounded_read(receipt), bounded_read(graph))
    report["local_archive_verified"] = True
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo", "archive", "receipt", "graph"):
        p.add_argument("--" + flag, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.repo, a.archive, a.receipt, a.graph), sort_keys=True, indent=2))

if __name__ == "__main__":
    main()
