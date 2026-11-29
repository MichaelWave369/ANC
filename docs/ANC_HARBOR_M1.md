# Operation ANCHOR: HARBOR — M1 source and compatibility review

Status: REVIEW_REQUIRED. No MuseHub repository created, imported or
published; no identity, delegation, funds or remote calls. Gabriel's
specific instructions have not been received in this review.

## Completed research baseline

S5b PR #58 merged 857d2000248b801a154a7ade44af4de70b38f173, 39/39 workflows passed.
Artifact 15328921001 (run 46307248228), tested commit
a1d9ccdcbbbbcc53790fe4b955ec5f981e9effae has tree
e14b0baaee979c3f48c3a560666720aeb140956a, matching the merge. report.json SHA-256
387afbda13ec839188d236b591b5e00d5e887cb35acbdae17dfaffe5869c657a.
PhiOS pin b85e3db7a2be3da10d9935f09cba98d557f13562.
144 traces / 1296 requests / 14 controls passed. On 4096-event
nine-request traces, Python repeat/mixed baseline versus reuse median
573.569/69.018 ms and 574.851/132.947 ms; release Rust 205.913/28.562
and 207.285/51.544 ms. Unique requests 576.119/577.241 and
207.845/206.861 ms respectively. Exact receipt comparisons;
no production cache, live network or token/GPU claim.

## Two separate integration lanes

A. Source distribution: public Muse getting-started documentation
https://musehub.ai/muse/getting-started describes a code-domain repository,
Git import bridge, registered identity and signed push. It documents
limitations in the referenced 0.2.1rc20 importer: flattened merges,
ignored paths/modes and unsigned imported commits. Verify the actual
installed version and behavior rather than assuming those limitations
remain unchanged. Prefer a disposable checkout and an explicitly reviewed
snapshot to importing full history by default. Preserve GitHub as
source of record, provenance and license notices. Verify exact imported
content and attest only the facts actually checked. No force checkout
or export in the original working tree. An eventual native signed
publication is not a retroactive signature over all Git commits.

B. Payment interoperability: the public identity guide
https://musehub.ai/muse/identity describes Ed25519 MPay claims in nanoMUSE.
ANC R2 currently expects a local chain 43112 EVM-style HTTP 402 quote,
with channel and optional EIP-3009 rails, not that claim contract.
Do not equate these schemes, translate amounts or infer settlement.
https://musehub.ai/muse/identity/mpay could not be retrieved during this
review. Public documentation is mutable; it is not a pinned, approved
protocol contract. Obtain Gabriel's specific instructions, intended
rail/version/commit, chain and asset scope, identity/authorization
boundary, and synthetic accepted/rejected vectors. Existing R2 is
structural/unverified and remains unchanged. No new payment adapter
until protocol selection; ANC remains advisory, no live funds.

## Source candidate review

The fixed baseline is the merged S5b commit, not a moving branch
or uncommitted checkout. The new offline inventory reads only Git
blob objects reachable from its tree; verifies Git blob IDs, records
per-file SHA-256, modes and sizes, and computes a deterministic
inventory hash. GitHub tree census: 254 regular blobs. Binary files,
sensitive filenames, selected credential-like markers and generated
paths are review flags; no matching bytes are printed. This is not
a history scan, comprehensive secret detector, binary inspection,
license audit, independent security audit or release approval.
No automatic filtering or deletion. All reviews remain held even
if no flag appears. Inventory excludes this later M1 PR by design;
rerun a newly reviewed pinned snapshot if publishing newer content.

CI independently runs inventory twice and requires byte-identical
output, with seven synthetic flag checks. No new runtime dependencies.

## Release gates

1. Review Gabriel's non-secret instructions and choose source-only
   publication versus capability integration. Confirm target, CLI
   version, ownership, and permitted publication scope.
2. Human review every flagged file and all binary/license/provenance
   material; inspect history separately if history import is chosen.
   Independently review security boundaries; verify no credentials,
   private receipts, operational configs or secrets would be published.
3. Establish signed Muse identity using operator-controlled key storage;
   never request/export mnemonics or private keys. Dry-run in an isolated
   copy, compare imported snapshot against the approved inventory.
4. M2: maintainer-approved offline conformance vectors with explicit
   nonauthorizing results. No production or live payment actions.
5. M3: separate operator-approved publication only after review,
   exact snapshot and target confirmation. No implicit authorization
   from CI or this manifest.

References: public Muse getting-started, identity and MCP guides
(https://musehub.ai/muse/mcp), observed 2026-11-29. This is a review plan,
not verified compatibility or a deployment instruction.
