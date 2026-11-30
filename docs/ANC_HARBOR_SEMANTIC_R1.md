# HARBOR Semantic Convergence R1 — independent context selection benchmark

Gabriel reported an ANC MuseHub scan of 143 commits and, for fixture,
69 text-search files versus 16 traced files, 23 direct callers,
26 dependents within three calls. User supplied screenshots also show
analyze_snapshot 20 dependents / 8 files, ThreatSignal 44 / 23.
Reference: https://musehub.ai/s/RxC3zmpg2rOzhkfV. The report could not
be retrieved for this review; scan commit, full paths, exact search
semantics and export schema are unverified. Do not claim parity or
derive a benchmark from invented Muse output. GitPorch R0.12 #64 is
merged; its manual CLI fidelity trial remains separate.

This research consumes candidate lists, not a replacement semantic
scanner. Pin ANC Git commit 1b0833692aa48f87c566a23044aa944ab0f17832 and tree
4c2a03136d88056db0a8055d136ca2a1d0f28ecf. Compare whole-file Python byte budgets against
ASCII identifier-boundary lexical search over tracked Python blobs.
This is not the same scope as MuseHub's reported multilingual search.
No model context, tokenizer, GPU or network measurements.
Three exact symbol definitions plus 11 independently inspected caller
file anchors (4/3/4, overlapping across targets). AST mechanics confirm
definition and same-name calls; anchors are reviewed examples, not an
exhaustive dependency oracle or general binding resolver. Test-named
functions are listed even in validation/; that is not actual coverage.
An unselected lexical hit is not necessarily irrelevant.

Run:
    python -m validation.semantic_context_r1 --repo .
Optional local candidate JSON (not a claimed MuseHub export format):
    {"schema":"phi369.anc.semantic-candidates.r1.v1","source_commit":"1b0833692aa48f87c566a23044aa944ab0f17832","target":"fixture","paths":["validation/rust_backend_r7c.py"]}
The example intentionally misses anchors. Supply actual reviewed,
same-revision paths after obtaining a MuseHub export. All paths must be
distinct tracked Python files at the exact pin; source pin is an operator
assertion, not proof of scanner provenance. Include definition separately
in context budget. Report missing known anchors, file/byte deltas and
both set differences. No claim of recall, false positives, authorization
or production readiness. No raw source is emitted. CI uses only synthetic
candidate mechanics and real Git-only lexical baseline, no remote scan.

Next: ask Gabriel for documented source revision and structured
qualified-symbol/dependency edges with unresolved calls, test classification
and language scope. Compare on an exact common revision; freeze independent
positive and negative examples, including aliases, name collisions and
dynamic calls. Then evaluate bounded context budgets with PhiStream and
admitted reuse, and graph traversal inspired by NBGPocketMesh. PhiNet
placement and Agentora tasks remain simulation/advisory only; no automatic
test omission or autonomous merge. No upstream API assumed or modified.
