# Operation Keyhole Projection — S1

R9d PR #53 merged at 39c531e65a4c9359d83447fc50cda70c67c0f2e3; its 34 CI workflows were
queued at initial inspection. This independent experimental draft
does not assert R9d success. Do not promote S1 before baseline
reproduction and all relevant checks pass.

## Contract

    from anc.integrations.economic_projection_s1 import analyze_projection
    report = analyze_projection(wire, context=context,
                                prefixes=("root/1", "root/2/3/4"),
                                backend="rust")

Explicit Python or Rust; no auto/fallback. Tuple of 1–27 distinct
canonical prefixes (depth 0–3); normalized lexical order, LF-delimited
native query bytes (max 296 bytes). No wildcard, implicit ancestor
or descendant expansion, or repeated entries. Each row has the exact
same fields and values as the full 820-prefix report. Full snapshot
validation, independent context, canonical digest and mesh aggregation
remain mandatory even for one row. Python builds the mesh once;
Rust reuses the existing validated observation. Existing full-report
format and hashes must remain unchanged.

Output schema phi369.anc.snapshot.projection.s1.v1 carries
snapshot_digest, requested_prefixes, selected prefixes, false
projection_complete and all three false authority flags. No canonical
input, event rows or global work counters returned. A digest commits
to an observation, not a proof of row inclusion or authenticity.
Unknown and unscoped coverage remains distinct; root is an explicit
aggregate, not permission to reveal all underlying records.
Overlapping prefixes are allowed, but must not be summed across levels.
This is output projection, NOT access control, anonymization, data
minimization at input, or a guarantee against inference. Caller
separately decides which prefixes can be disclosed.

## Experiment

27 report comparisons across three seeds and three snapshot scales;
each uses a root, nine first-level prefixes and up to 27 scoped leaves.
Compare every selected row to full reference and independent flat
oracle; compare native outputs to Python, reorder invariance, unknown
and unscoped controls, max uint256 totals, invalid whole snapshot,
malformed query and unavailable backend tests. Run existing six pinned
R9d full-report hashes before/after native wheel installation.
Record canonical JSON byte counts of full vs projected reports; these
are deterministic output sizes, not measured throughput, bandwidth,
latency, allocator memory or compression. Full vs projected includes
intentional schema and canonical-input omission. No performance gate.
No new dependencies, payment authority, integration defaults or WASM
surface changes. Fresh CI required. Next: separate timing and memory
experiment, then optional browser and PhiOS projection interfaces.
