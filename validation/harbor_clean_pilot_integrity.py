"""Operator-side integrity review of a completed clean local public pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from validation.harbor_clean_baseline import PIN, TREE
from validation.harbor_clean_census_review import inspect, read_report
from validation.harbor_clean_runtime import prepare_cases
from validation.harbor_controlled_p0 import sha
from validation.harbor_controlled_p1 import canonical, exact, load
from validation.harbor_controlled_p2a import ARMS, MAX_RESPONSE, check_response
from validation.harbor_controlled_p2b import bounded, digest_field
from validation.harbor_controlled_p2d import SETTINGS, split_review

def same(a, b):
    return canonical(a) == canonical(b)

def checked_result(result, rows, p, m, profile):
    if type(result) is not dict:
        raise ValueError("result shape")
    status = result.get("status")
    if status in ("HELD_ALL_ARM_CAPACITY", "NOT_RUN_AFTER_RUNTIME_FAILURE"):
        exact(result, "status response")
        if result["response"] is not None:
            raise ValueError("unexpected response")
        return status
    if status == "RUNTIME_FAILURE":
        exact(result, "status error_type response")
        if (result["response"] is not None or type(result["error_type"]) is not str
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", result["error_type"])):
            raise ValueError("runtime failure record")
        return status
    exact(result, "prompt_tokens completion_tokens elapsed_ns finish_reason raw_sha256 "
                  "raw_bytes prompt_prefix_observed raw_text response status")
    if (type(result["prompt_tokens"]) is not int
            or result["prompt_tokens"] != m["receipt"]["model_prompt_tokens"]
            or result["prompt_prefix_observed"] is not True):
        raise ValueError("runtime accounting claim")
    bounded(result["completion_tokens"], 0, profile["output_reserve"])
    bounded(result["elapsed_ns"], 0, 2**63-1)
    size = bounded(result["raw_bytes"], 0, 2**63-1)
    digest_field(result["raw_sha256"])
    if type(result["finish_reason"]) is not str or len(result["finish_reason"]) > 128:
        raise ValueError("finish reason")
    if size > MAX_RESPONSE:
        if result["raw_text"] is not None or result["response"] is not None or status != "RESPONSE_TOO_LARGE":
            raise ValueError("oversized response record")
        return status
    if type(result["raw_text"]) is not str:
        raise ValueError("missing retained raw text")
    raw = result["raw_text"].encode("utf-8")
    if len(raw) != size or sha(raw) != result["raw_sha256"]:
        raise ValueError("raw response identity")
    if result["finish_reason"] != "stop":
        expected, response = "NON_STOP_COMPLETION", None
    else:
        try:
            response = check_response(raw, rows, p["paths"])
            expected = "VALID_RESPONSE_PENDING_REVIEW"
        except (ValueError, TypeError, KeyError, RecursionError):
            expected, response = "INVALID_RESPONSE", None
    if status != expected or not same(response, result["response"]):
        raise ValueError("response disposition mismatch")
    return status

def review(root, files):
    rows, tasks, cases, anchors = prepare_cases(root)
    census, _ = inspect(cases, anchors, files["census"])
    identity = census["identity"]
    profile = identity["profile"]
    start, pilot, mapping, packet, summary = (load(files[k]) for k in
        ("start", "pilot", "mapping", "packet", "summary"))
    exact(start, "identity task_id generation_requested settings")
    exact(pilot, "task_id order private_run_key")
    exact(mapping, "identity task_id order entries")
    exact(packet, "schema source_commit source_tree packets human_quality_measured")
    exact(summary, "schema identity measured_inputs arithmetic_fit_count all_arm_arithmetic_fit "
                   "task_id model_execution_attempted local_syntax_not_musehub human_quality_measured "
                   "confirmatory_results joint_protocol_approved publication_approved statuses valid_responses")
    task_id = pilot["task_id"]
    task = next((t for t in tasks if t["id"] == task_id), None)
    if task is None or any(v["task_id"] != task_id for v in (start, mapping, summary)):
        raise ValueError("pilot task identity")
    if (not all(same(v["identity"], identity) for v in (start, mapping, summary))
            or start["generation_requested"] is not True or not same(start["settings"], SETTINGS)):
        raise ValueError("pilot start identity or settings")
    order = pilot["order"]
    if (type(order) is not list or len(order) != 4 or any(type(a) is not str for a in order)
            or set(order) != set(ARMS) or mapping["order"] != order):
        raise ValueError("pilot order")
    key = pilot["private_run_key"]
    if type(key) is not str or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("private run key")
    inputs = {a: cases[(task_id, a)] for a in ARMS}
    ms = {m["arm"]: m for m in census["measurements"] if m["task_id"] == task_id}
    entries = mapping["entries"]
    if type(entries) is not list or len(entries) != 4:
        raise ValueError("mapping coverage")
    results = {}
    for arm, entry in zip(ARMS, entries):
        exact(entry, "blind_id arm messages_sha256 payload_sha256 token_ids_sha256 response_sha256 result")
        if entry["arm"] != arm:
            raise ValueError("mapping order")
        checked_result(entry["result"], rows, inputs[arm], ms[arm], profile)
        results[arm] = entry["result"]
    eligible = census["all_arm_arithmetic_fit"][task_id]
    failed = False
    for arm in order:
        status = results[arm]["status"]
        if not eligible:
            if status != "HELD_ALL_ARM_CAPACITY":
                raise ValueError("all-arm hold violated")
        elif failed:
            if status != "NOT_RUN_AFTER_RUNTIME_FAILURE":
                raise ValueError("execution after runtime failure")
        else:
            if status in ("HELD_ALL_ARM_CAPACITY", "NOT_RUN_AFTER_RUNTIME_FAILURE"):
                raise ValueError("unexpected skipped arm")
            failed = status == "RUNTIME_FAILURE"
    packets, expected_mapping = split_review(task, inputs, ms, results, bytes.fromhex(key))
    if not same(entries, expected_mapping):
        raise ValueError("private mapping commitments")
    expected_packet = dict(schema="phi369.anc.harbor.clean-public-pilot-review.v1",
                           source_commit=PIN, source_tree=TREE, packets=packets, human_quality_measured=False)
    if not same(packet, expected_packet):
        raise ValueError("review packet mismatch")
    expected_summary = dict(schema="phi369.anc.harbor.clean-runtime.v1", identity=identity,
        measured_inputs=24, arithmetic_fit_count=sum(m["capacity"]["arithmetic_fits"] for m in census["measurements"]),
        all_arm_arithmetic_fit=census["all_arm_arithmetic_fit"], task_id=task_id,
        model_execution_attempted=eligible, local_syntax_not_musehub=True,
        human_quality_measured=False, confirmatory_results=False, joint_protocol_approved=False,
        publication_approved=False, statuses={a: results[a]["status"] for a in ARMS},
        valid_responses=sum(r["response"] is not None for r in results.values()))
    if not same(summary, expected_summary):
        raise ValueError("pilot summary mismatch")
    # Deliberately omit private key, mapping, arm labels, raw responses and token counts.
    return dict(schema="phi369.anc.harbor.clean-pilot-integrity.v1", source_commit=PIN, source_tree=TREE,
        task_id=task_id, reviewer_packet_sha256=sha(files["packet"]),
        checked_record_sha256={k: sha(v) for k,v in sorted(files.items())},
        packet_mapping_consistent=True, responses_structurally_checked=True,
        all_arm_hold_consistent=True, valid_responses=summary["valid_responses"],
        native_execution_independently_verified=False, human_quality_measured=False,
        operator_provenance_verified=False, joint_protocol_approved=False,
        publication_approved=False, disposition="HELD_OPERATOR_AND_REVIEWER_PROVENANCE")

def read_run(directory):
    paths = dict(census="operator-only/census.json", start="operator-only/run-start.json",
                 pilot="operator-only/pilot-start.json", mapping="operator-only/mapping.json",
                 packet="reviewer/packet.json", summary="operator-only/summary.json")
    if directory.is_symlink() or any((directory / p).is_symlink() for p in ("operator-only", "reviewer")):
        raise ValueError("trusted local run directory required")
    return {k: read_report(directory / p) for k,p in paths.items()}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(review(a.repo, read_run(a.run)), sort_keys=True, indent=2))

if __name__ == "__main__":
    main()
