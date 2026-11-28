# ANCHOR Rust Native R7b — Python relational reports

R7a merged at f3e56bbdc4f51f33b373be506918c7d1bf2840d3.
All 26 workflows passed. Run 46189980883 artifacts 15281595043,
15281475441, 15281257774, 15281208015, 15281054089, 15280494067:
all six Windows/Linux CPython 3.11–3.13 reports identical (7 accepted,
23 rejected, 3 deterministic calls), and Cargo.lock byte-identical.
Tested commit fcbdd1abab91fc9a9fa0b02c5c29e1ae9ad04c51 tree matches
merged tree 43b6168a4d6bcbb9313ff693e66a7bb32194b327.
Lock SHA-256 d500f7ed08d7d777e27c8f2d09d9b126119eeb38c84ac9a9ae27f9c1b4628eb5,
Git blob 9a76dc00a07b447699c3213e03b1dffde1f5e3cd (39 packages).
Pinned exactly; no dependency additions. Independent audit outstanding.

    import json
    import _anc_native
    result = json.loads(_anc_native.analyze_relations(wire, context, queries))

All arguments bytes. Queries empty or up to 27 LF-separated triples,
each three comma-separated canonical leaf paths, e.g.
root/1/1/1,root/1/1/2,root/1/1/3. No trailing LF. Independent context,
same bounded P2 parser, native graph and exact decimal sums. Returns
R4b report: structure, sorted directed junctions, temporal triangle
witnesses, snapshot digest, false authority/evidence_verified/real_funds.
Unknown coverage is not absence; graph properties describe reported
edges only. Temporal witness is not proof of causal intent or settlement.
The R4b CLI and Python binding share one report generator. Original
R7a API version unchanged; separate RELATIONAL_API_VERSION.
No network, filesystem, signing, replay, authority or silent fallback.
GIL retained; no speedup claim.

Six new wheel jobs run 34 accepted relational cases and 10 rejection
cases against the independent R4b oracle, plus existing R7a and R4b CI.
No package publication or production adoption. R7c: explicit backend
selection, application-level tests and measured resource usage.
