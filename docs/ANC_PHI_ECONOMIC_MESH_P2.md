# Phi Economic Mesh — Phase II P2: pocket evidence contract

**Synthetic reports / ANALYZE_ONLY / authority NONE.** Additive ANC research,
not a deployed mesh, wallet, payment verifier, identity service or risk gate.
No change to Agentora, NBGPocketMesh, AlterMath, PhiMemory9 or Muse.

## Research references (inspected revisions)

- NBGPocketMesh 7912d5bab40effb621906833f0ab83bad511018f:
  docs/POCKET_ALBUM_V0.md (typed contracts and bounded local paths),
  docs/E2T_TOPOLOGICAL_KEYHOLE_R1.md (graph invariants and relabeling),
  docs/PHI_MYCELIUM_R8.md (explicit budgets and synthetic grants).
- Altermath 99a40f6f8e6f4ded656dd3655778dfffa72a3754:
  docs/keyhole-transfer-r28.md (equal observation budgets and relabeling),
  docs/CAUSAL_POCKET_MACHINE_R1.md (explicit causal dependencies).
- ANC P1: existing 12-face scorer is a ring, not validated economic geometry.

This schema is inspired by those interfaces, not source reuse or a claim
of implemented cross-repository runtime compatibility.

## Finite logical address space

root/i/j/k, each index 1–9. Up to 729 leaves; allocate only scoped leaves.
Prefixes represent potential roll-up groups; no actual spatial adjacency,
community membership, infinite grid, storage allocator or graph aggregation
in P2. Payer/payee are distinct logical leaves, NOT verified agents.
Cross-pocket observations are allowed across any prefix. Do not interpret
address proximity or a common parent as trust, identity or economic affinity.

## Snapshot

Input is UTF-8 JSON bytes, capped at 2 MiB, exact schema and keys. A separate
trusted caller provides window_start, window_end, as_of and expected leaf
scope. UTC integer seconds, start inclusive/end exclusive, window <=7 days,
end <= as_of. Each scoped leaf has exactly one coverage record:
unknown or reported_partial. Neither is a completeness claim. Zero observed
events is not evidence of zero activity. No automatic absence inference.

A record describes a synthetic transfer report with event ID, payer/payee
leaf, occurrence time, observation time, amount_atomic (canonical positive
uint256 decimal string or null for unknown), delivery (reported_delivered,
reported_not_delivered, unknown), opaque source_ref and SHA-256-shaped
source_digest. Fixed synthetic unit only: no real asset, chain or wallet.
No future observation relative to cutoff, event labels, executable fields
or authorization flags. Both endpoints need partial reported coverage.
Events are limited to 4096 per snapshot. Duplicate event IDs, including
exact duplicates, reject the snapshot; an identical source digest across
records is allowed and does not imply independent evidence. Digests are
shape-checked, not authenticated or proof that a source exists.

Collections sort by leaf path/event ID. Canonical Python JSON uses ASCII
escapes, sorted keys and compact separators. SHA-256 of domain string,
zero byte and canonical bytes binds the normalized snapshot. Not RFC 8785,
a signature or cross-language conformance proof. No automatic public
publication. Context time, membership, source references and records must
be provisioned independently before any real evaluation; current fixture
calls supply them without authentication. Source identifiers may leak
relationships and should remain local. No persistent replay journal,
identity resolution or actual resource/payment decision.

## Reproduce

    python -m unittest -v tests.test_economic_pocket_p2

Tests cover 729 unique paths, sparse cross-boundary records, explicit
unknowns, canonical ordering, immutable snapshots, scope/causal mismatch,
bounds, provenance shape, duplicate records and injected authority fields.

## Phase II next gates

P3: sparse recursive aggregates with flat-ledger oracle; preserve unknown
counts, distinct boundary/internal flow and exact integer accounting.
P4: directed temporal junction graph; compare relabeling-invariant metrics
and matched topology controls against conventional graph analysis.
P5: selective Keyhole observation with equal budgets and held-out traces.
P6: continuity/capture hypotheses; no inference of intent from structure.
P7: signed cross-repository evidence; independent trust and replay review.
P8: comparative graph evaluation and explicit negative results.
P9: reproducible package. Existing payment authority boundaries unchanged.
