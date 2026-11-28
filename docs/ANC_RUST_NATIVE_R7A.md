# ANCHOR Rust Native R7a — read-only Python extension

R6c3 merged at e3c9c4a494cfea033c11764ac8fc5d81fe4a83c9,
25 workflows green. R7a adds anc-python, an isolated PyO3 cdylib
built as an experimental local wheel. Direct dependency PyO3 0.23.5
and build tool maturin 1.8.3 pinned. Combined lock resolved in CI,
compare all six platform/interpreter artifacts and pin before
adoption. Existing workspaces and locks unchanged. No compiler
execution in authoring environment; CI is the execution gate.

    import json
    import _anc_native
    report = json.loads(_anc_native.analyze_snapshot(wire_bytes, context_bytes))

Context is the independent P2 SnapshotContext JSON, never derived from
the untrusted snapshot. Both arguments must be bytes, with 2 MiB wire
and 32768 byte context bounds. Native strict parser, exact uint256
aggregation, native SHA-256. Shares the existing R3b report generator
with the native CLI, not a second implementation of aggregation.
Return JSON string with canonical snapshot, digest, all 820 prefix
aggregates, exact decimal strings for sums and signed net, work
counts, and false authority/evidence_verified/real_funds flags.
Invalid inputs raise ValueError (argument type errors TypeError);
no Python or subprocess fallback. No state, disk access, signing,
wallet, network, replay consumption, grants or payment execution
through this API. Unknown coverage remains unknown. GIL retained
during bounded computation; concurrent call test is determinism,
not a throughput or parallelism benchmark. R3b's restricted parser
profile remains in effect.

Windows/Linux x Python 3.11/3.12/3.13 matrix builds and installs
real wheels, checks extension origin, seven positive full 820-prefix
comparisons, 23 negative cases, three concurrent deterministic calls.
Maximum fixture has 729 leaves and 4096 uint256 maximum events.
No package publication, automatic integration switch or claim of
speedup. New wheels are CI artifacts only, not production distributions.
Independent dependency review, platform provenance and performance
measurement remain future work. R7b: pin lock and bounded relational
API; R7c: explicit backend selection and cross-language integration
tests. Keep persistent replay acceptance unexposed until reviewed.
