"""Offline clean-census consistency review; optional independent local recount."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

from validation.harbor_clean_baseline import PIN, TREE, PROTOCOL
from validation.harbor_clean_pilot import FULL_PAYLOAD_SHA
from validation.harbor_clean_runtime import prepare_cases, census
from validation.harbor_controlled_p0 import sha
from validation.harbor_controlled_p1 import canonical, exact, load, MAX_RECEIPT
from validation.harbor_controlled_p2a import RUBRIC
from validation.harbor_controlled_p2b import bounded, context_check, digest_field
from validation.harbor_controlled_p2c import MAX_CONTEXT, RENDERER, render, model_hash

def read_report(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular local census required")
    with path.open("rb") as stream:
        return stream.read(MAX_RECEIPT + 1)

def inspect(cases, anchors, raw):
    report = load(raw)
    exact(report, "identity architecture declared_training_context measurements "
                  "all_arm_arithmetic_fit actual_local_tokenizer_counted "
                  "runtime_capacity_verified model_execution")
    identity = report["identity"]
    exact(identity, "source_commit source_tree full_payload_sha256 protocol_sha256 "
                    "historical_rubric_sha256 anchor_checks_sha256 llama_cpp_python_version "
                    "platform python profile requested_gpu_layers renderer")
    pins = dict(source_commit=PIN, source_tree=TREE, full_payload_sha256=FULL_PAYLOAD_SHA,
                protocol_sha256=sha(PROTOCOL.read_bytes()),
                historical_rubric_sha256=sha(RUBRIC.read_bytes()),
                anchor_checks_sha256=sha(canonical(anchors)),
                renderer="RAW_JSON_MESSAGES_V1_NOT_MODEL_CHAT_TEMPLATE")
    if any(identity[k] != v for k, v in pins.items()):
        raise ValueError("clean census identity mismatch")
    for value in (identity["llama_cpp_python_version"], identity["platform"],
                  identity["python"], report["architecture"]):
        if type(value) is not str or not 1 <= len(value) <= 512 or not value.strip():
            raise ValueError("runtime label")
    bounded(identity["requested_gpu_layers"], -1, 256)
    profile = identity["profile"]
    exact(profile, "model_digest tokenizer_digest template_digest effective_context output_reserve")
    digest_field(profile["model_digest"])
    if (profile["tokenizer_digest"] != profile["model_digest"]
            or profile["template_digest"] != sha(RENDERER)):
        raise ValueError("tokenizer or renderer identity mismatch")
    capacity = bounded(profile["effective_context"], 512, MAX_CONTEXT)
    reserve = bounded(profile["output_reserve"], 1, 8192)
    trained = bounded(report["declared_training_context"], 1, 2**31-1)
    if reserve >= capacity or capacity > trained:
        raise ValueError("declared capacity mismatch")
    if (report["actual_local_tokenizer_counted"] is not True
            or report["runtime_capacity_verified"] is not False
            or report["model_execution"] is not False):
        raise ValueError("census stage claims")
    measurements = report["measurements"]
    if type(measurements) is not list or len(measurements) != len(cases) or len(cases) != 24:
        raise ValueError("census coverage")
    results = []
    fits = {}
    for (task, arm), record in zip(cases, measurements):
        exact(record, "arm task_id payload_sha256 receipt token_ids_sha256 capacity")
        p = cases[(task, arm)]
        if (record["arm"] != arm or record["task_id"] != task
                or record["payload_sha256"] != p["payload_sha256"]):
            raise ValueError("census case identity or order")
        digest_field(record["token_ids_sha256"])
        receipt = record["receipt"]
        calculated = context_check(p, profile, receipt)
        if (receipt["origin"] != "OPERATOR_SUPPLIED"
                or receipt["runtime_capacity_verified"] is not False
                or receipt["rendered_prompt_sha256"] != sha(render(p))
                or canonical(record["capacity"]) != canonical(calculated)):
            raise ValueError("census receipt or arithmetic mismatch")
        fit = calculated["arithmetic_fits"]
        fits[task] = fits.get(task, True) and fit
        results.append(dict(task_id=task, arm=arm, prompt_tokens=receipt["model_prompt_tokens"],
                            remaining_tokens=calculated["remaining_tokens"], arithmetic_fits=fit))
    if canonical(fits) != canonical(report["all_arm_arithmetic_fit"]):
        raise ValueError("all-arm admission mismatch")
    summary = dict(schema="phi369.anc.harbor.clean-census-review.v1",
        source_commit=PIN, source_tree=TREE, census_sha256=sha(raw),
        model_digest=profile["model_digest"], measured_inputs_claimed=len(results),
        arithmetic_fit_count=sum(x["arithmetic_fits"] for x in results),
        all_arm_arithmetic_fit=fits, cases=results, input_identity_checked=True,
        arithmetic_consistency_checked=True, tokenizer_recount_matched=False,
        runtime_capacity_verified=False, operator_provenance_verified=False,
        model_execution=False, quality_measured=False, joint_protocol_approved=False,
        publication_approved=False, disposition="HELD_TOKENIZER_RECOUNT_AND_RUNTIME_REVIEW")
    return report, summary

def compare_recount(report, cases, arch, trained, records):
    if (arch != report["architecture"] or trained != report["declared_training_context"]
            or list(records) != list(cases)):
        raise ValueError("recount metadata or coverage mismatch")
    expected = [dict(arm=arm, **records[(task, arm)]) for task, arm in cases]
    if canonical(expected) != canonical(report["measurements"]):
        raise ValueError("independent local recount differs")

def run(root, raw, model=None):
    _, _, cases, anchors = prepare_cases(root)
    report, summary = inspect(cases, anchors, raw)
    if model is not None:
        identity = report["identity"]
        profile = identity["profile"]
        digest = profile["model_digest"]
        if (model_hash(model) != digest or
                importlib.metadata.version("llama-cpp-python") != identity["llama_cpp_python_version"]):
            raise ValueError("recount model or installed library identity mismatch")
        from llama_cpp import Llama
        backend = Llama(model_path=str(model), vocab_only=True, n_ctx=512,
                        n_gpu_layers=0, verbose=False)
        try:
            arch, trained, records = census(backend, cases, profile)
        finally:
            backend.close()
        if model_hash(model) != digest:
            raise ValueError("model changed during recount")
        compare_recount(report, cases, arch, trained, records)
        summary.update(tokenizer_recount_matched=True,
                       disposition="HELD_RUNTIME_AND_PROVENANCE_REVIEW")
    return summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--census", type=Path, required=True)
    p.add_argument("--recount-local-model", type=Path,
                   help="explicitly opt into local vocabulary-only recount")
    a = p.parse_args()
    print(json.dumps(run(a.repo, read_report(a.census), a.recount_local_model),
                     sort_keys=True, indent=2))

if __name__ == "__main__":
    main()
