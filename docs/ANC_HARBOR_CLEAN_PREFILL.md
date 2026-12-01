# HARBOR — First Light: native prefill diagnostic

PR #81 merged 9590df157bbdf8802a915c9776f3aa09986c4001.
Its head d633926d3ef87f506862600f2b0fab4e4f1d8c8d had 62/62
successful PR workflows, including clean census review run 46582021694.

This stage adds an explicitly authorized local single-arm diagnostic.
It is NOT a four-arm pilot, a benchmark, an answer generation run,
or evidence that the full corpus fits.

From a trusted full checkout, after obtaining a real clean census:

    python -m validation.harbor_clean_prefill --repo . --census harbor-clean-census/operator-only/census.json --model path/to/model.gguf --task P06 --arm LEXICAL --approval RUN_CLEAN_SINGLE_ARM_PREFILL --out harbor-prefill-p06-lexical

Use the exact installed llama-cpp-python version, trusted GGUF digest
and context/GPU settings committed in the census. The command first
reconstructs and inspects the 24 inputs, repeats the vocabulary-only
census locally, checks all measurement commitments and declared context,
and hashes the GGUF before and after the recount and prefill.

If the selected arm overflows, no inference runtime is allocated.
A smaller arm may be diagnosed even when another arm overflows.
The four-arm pilot's all-arm hold remains unchanged. There is no
truncation, context resizing, automatic retry or fallback.

A fitting arm can proceed to an actual local prefill: verify runtime
metadata and allocated context, reproduce the exact tokenizer output,
reset token state, evaluate the input tokens, and verify retained token
count and identity. No completion is requested; the output reserve is
not verified by generation. The runtime and model may still fail to
allocate, especially at long contexts; do not force a larger context.
The elapsed time is a single observation, not comparative latency.

The operator chooses a new private output directory. start.json records
intent; prefill-start.json records the attempt before allocation;
summary.json is written only after the operation finishes and model
identity is rechecked. Missing summary means incomplete evidence.
POSIX permissions are not Windows ACLs: use trusted local storage.
Do not automatically publish private diagnostics.

CI uses fake backends, not actual GGUF allocation, tokenization or
inference. Native API observations are not hardware attestation,
scanner provenance, quality measurement, or joint protocol approval.
Existing source pins and comparative-pilot admission rules are unchanged.
