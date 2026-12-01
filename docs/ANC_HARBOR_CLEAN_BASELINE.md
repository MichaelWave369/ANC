# HARBOR — clean source baseline candidate

ANC #75 merged 9a074bf23a3edd7df1584c4c1d07ff3d43b5216e; tree 90a5384b1f123e2a8b2de91288137a929d3c4eb2.
56/56 workflows passed; active engineering scope run 46542573797
job 142284804116 scanned 308 tracked entries, 0 flagged files,
31 pytest regressions passed, 27 unittest regressions passed, and
3 scope guard unit tests passed. Scope guard retains the historical
notice exception. This is not a comprehensive provenance/rights audit.

New candidate source revision is the exact #75 merge. Git tree census:
127 Python blobs, 14 explicit exclusions (Phase II controlled harness,
its tests and active-scope guard/test), 113 candidate files totaling
511322 source bytes. This excludes benchmark machinery and its public
rubric-related evaluation logic from model context. Six pilot targets
remain in scope. Relative to original P0: 10 removed Python files,
4 changed retained files (three package metadata files and one runtime
test), all other retained Python blob IDs identical. This is a different
corpus, not an optimization result or direct quality comparison.
Public pilot prompts remain exploratory; not held-out tasks.

CI verifies all pinned tracked Git blob identities, active scope guard
and exact census, then measures full and six lexical contexts with
P0 framing and cl100k_base tiktoken 0.12.0. Deterministic report.
No graph retrieval or model execution. Source pin, exclusions and
protocol are separate from historical P0–P2d. Existing workflows and
historical evidence untouched. P1–P2d currently still use historical
source and cannot be used as the clean study runner until adapted.
New clean corpus needs fresh source-bound graph, rubric anchor review,
native tokenizer fit and revised protocol approval. No claim of live
MuseHub compatibility or approval.

For publication, use a separately reviewed snapshot-only export of
the cleaned source tree, not a full historical Git import. Keep
historical rights notice and exact source provenance. No publication
authorized or performed by this milestone.
