# HARBOR — Sounding: clean census review

PR #80 merged cfa48b65b8b23c7444fc471e882a402963d8370e.
Its exact head 65f9e2a07299549cb7b70b6a6de62f52f0d07caf had
61/61 successful PR workflow runs, including Bridgekeeper run 46567800691.

This stage reviews the existing clean runtime operator-only census.json.
It reconstructs the 24 exact pinned input cases and 18 evidence anchors,
checks the source, protocol, rubric, renderer and model identity claims,
recomputes capacity arithmetic and all-arm hold decisions, and requires
exact case coverage and order. JSON is bounded to 512 KiB. Reports with
duplicate fields, stale pins or inconsistent calculations fail closed.

From a trusted full checkout, after running the clean local census:

    python -m validation.harbor_clean_census_review --repo . --census harbor-clean-census/operator-only/census.json

Offline inspection verifies input identity and internal arithmetic only.
A coordinated false count and matching arithmetic can pass this check.
The model and tokenizer digests are claims; they do not attest to the
operator or to actual tokenizer execution.

To explicitly opt into a local vocabulary-only repeat using the same
trusted single-file GGUF and installed llama-cpp-python version:

    python -m validation.harbor_clean_census_review --repo . --census harbor-clean-census/operator-only/census.json --recount-local-model path/to/model.gguf

The repeat hashes the local model before and after, checks the installed
version, recomputes token counts and token-ID commitments for all 24 cases,
and compares all measurement records and declared architecture/context.
It does not allocate a generation runtime or independently attest to
the native library binary, platform, GPU, operator, or hardware.
Do not download a model or install dependencies via this command.
Even matching recounts remain held for runtime and provenance review.

CI uses synthetic tokenizer fixtures, not actual GGUF inference or
capacity evidence. No scanner import, publication, rights clearance,
human quality rating or joint study approval. Keep original private
operator reports local; do not automatically upload the review summary.
The existing clean pilot runner and historical pins are unchanged.

Next: real local census and optional recount with a trusted installed
model, then an explicitly approved native runtime witness if feasible.
The external scanner track remains separately held.
