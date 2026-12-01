"""Explicit clean-corpus native prefill diagnostic, not a comparison or generation."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform

from validation.harbor_clean_baseline import PIN, TREE
from validation.harbor_clean_census_review import inspect, compare_recount, read_report
from validation.harbor_clean_runtime import prepare_cases, census
from validation.harbor_controlled_p0 import sha
from validation.harbor_controlled_p2a import ARMS
from validation.harbor_controlled_p2c import model_hash, runtime_probe, train_context
from validation.harbor_controlled_p2d import write_new

APPROVAL = "RUN_CLEAN_SINGLE_ARM_PREFILL"

def diagnostic_plan(cases, report, task, arm, approval):
    if approval != APPROVAL:
        raise ValueError("explicit single-arm prefill approval required")
    key = (task, arm)
    if arm not in ARMS or key not in cases:
        raise ValueError("unknown clean public pilot case")
    records = {(m["task_id"], m["arm"]): m for m in report["measurements"]}
    if list(records) != list(cases):
        raise ValueError("census case coverage or order")
    record = dict(records[key])
    del record["arm"]
    return cases[key], record, report["all_arm_arithmetic_fit"][task]

def observe(runtime, p, record, profile, arch, trained):
    if not record["capacity"]["arithmetic_fits"]:
        raise ValueError("selected arm overflows; no prefill")
    if train_context(runtime) != (arch, trained):
        raise ValueError("runtime metadata drift")
    return runtime_probe(runtime, p, record, profile)

def local_run(root, raw, model, task, arm, approval, out):
    _, _, cases, anchors = prepare_cases(root)
    report, _ = inspect(cases, anchors, raw)
    p, record, all_fit = diagnostic_plan(cases, report, task, arm, approval)
    identity = report["identity"]
    profile = identity["profile"]
    digest = profile["model_digest"]
    version = identity["llama_cpp_python_version"]
    if (importlib.metadata.version("llama-cpp-python") != version
            or model_hash(model) != digest):
        raise ValueError("census model or installed library identity mismatch")
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    summary = dict(schema="phi369.anc.harbor.clean-prefill-diagnostic.v1",
        source_commit=PIN, source_tree=TREE, census_sha256=sha(raw),
        task_id=task, arm=arm, model_digest=digest, profile=profile,
        llama_cpp_python_version=version, platform=platform.platform(),
        python=platform.python_version(), requested_gpu_layers=identity["requested_gpu_layers"],
        selected_arm_arithmetic_fits=record["capacity"]["arithmetic_fits"],
        all_arm_arithmetic_fit=all_fit, tokenizer_recount_matched=False,
        selected_arm_prefill=None, model_execution_attempted=False,
        actual_all_arms_runtime_fit_verified=False, reserved_output_generation_verified=False,
        operator_provenance_verified=False, answer_generation=False,
        quality_measured=False, confirmatory_results=False,
        local_syntax_not_musehub=True, joint_protocol_approved=False,
        publication_approved=False)
    write_new(out/"start.json", summary)
    from llama_cpp import Llama
    vocab = Llama(model_path=str(model), vocab_only=True, n_ctx=512,
                  n_gpu_layers=0, verbose=False)
    try:
        arch, trained, records = census(vocab, cases, profile)
    finally:
        vocab.close()
    if model_hash(model) != digest:
        raise ValueError("model changed during recount")
    compare_recount(report, cases, arch, trained, records)
    summary["tokenizer_recount_matched"] = True
    if not record["capacity"]["arithmetic_fits"]:
        summary["disposition"] = "HELD_SELECTED_ARM_CAPACITY"
    else:
        if model_hash(model) != digest:
            raise ValueError("model changed before prefill")
        write_new(out/"prefill-start.json", dict(census_sha256=sha(raw), task_id=task,
            arm=arm, model_digest=digest, answer_generation=False))
        runtime = Llama(model_path=str(model), vocab_only=False,
                        n_ctx=profile["effective_context"], n_batch=128,
                        n_gpu_layers=identity["requested_gpu_layers"], verbose=False)
        try:
            summary["model_execution_attempted"] = True
            summary["selected_arm_prefill"] = observe(runtime, p, record, profile, arch, trained)
        finally:
            runtime.close()
        summary["disposition"] = "SINGLE_ARM_PREFILL_OBSERVED_PENDING_REVIEW"
    if model_hash(model) != digest:
        raise ValueError("model changed; no completed witness")
    write_new(out/"summary.json", summary)
    return summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo", "census", "model", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--task", choices=[f"P{i:02}" for i in range(1, 7)], required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--approval", choices=[APPROVAL], required=True)
    a = p.parse_args()
    print(json.dumps(local_run(a.repo, read_report(a.census), a.model,
                               a.task, a.arm, a.approval, a.out),
                     sort_keys=True, indent=2))

if __name__ == "__main__":
    main()
