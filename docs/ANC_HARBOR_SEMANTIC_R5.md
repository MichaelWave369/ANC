# HARBOR Semantic R5 — governed metadata receipt reuse

R4 #63 merged e888f7a9eacfa02af42c4fc4eef23e547e0bf169; 44/44 workflows passed.
Run 46372551526 artifact 15355341671; tested
939f9a08fa6230bf9e0151c85ebac295facc6d70, tree 8c754723ce52de0a888352ada2358946c189adfc
matches merge. Report SHA-256
c2c3cee0c2f32a2fa0206a31dcae6d56f565cf86737c24d8a4480c2d0a99ef16.
132 CPU staging trials and 66 tokenizer trials completed.
Lexical/full graph/nine-node test-priority: 53,243/26,430/4,056
cl100k_base tokens, median tokenize 15.431/7.393/1.147 ms.
Pageable median staging 0.01488/0.00963/0.00650 ms.
Nine-node test-priority omitted three of four reviewed anchors.
No equivalent model performance or GPU/inference claim.

R5 uses actual pinned PhiMemory9 LivingStore and living_transport
(d6e5ab1bead458d9af37636d2e81782bf4314276) with disposable synthetic databases and public fixture keys.
Three invented metadata records bind publicly reported R4 context
commitments (report/source/graph/PhiStream pins, payload and token
digests, tokenizer, count and arm). No source or token arrays stored.
Not a real memory import. Binding comparisons are application-layer
controls, not an upstream store authorization policy. The store admits
metadata references only; exact packet receipt reuse is not context
payload retrieval, tokenization avoidance, or inference cache reuse.
Tests exercise same-session and reopened-store receipt reuse, new packet
distinction, expired/future-dated/tampered packet denial, missing and
withdrawn consent, stale policy, revoked gene and persistence across
restart; six binding drift controls per arm. Fresh transfer consent may
permit a previously withdrawn gene; revocation is separately tested.
No real credentials, remote transport, personal database, network dispatch,
authority, model execution, timing claim or production integration.
Deterministic report excludes random IDs and local keys. No changes to
PhiMemory9. CI pending. Scanner revision still unknown.
Next: verify actual receipt lifecycle results, then simulated placement
using exact payload sizes with explicit rounding and privacy controls.
