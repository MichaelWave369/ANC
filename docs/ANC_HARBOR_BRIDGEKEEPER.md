# HARBOR — Bridgekeeper receipt qualification

PR #79 merged 9c6190d06e37b974ed522ad7eff0d6333bb4bcb7.
Its exact head 0f328e556f7d55c94c12466f6663dcd48cb675b5 had
60/60 successful PR workflows; snapshot run 46563575681 passed
on Windows and Ubuntu (jobs 142356856048 and 142356856327).

This is a proposed ANC normalization contract, NOT a verified
GitPorch or MuseHub API, importer or scanner. No network access,
authentication, credentials, downloads, uploads or model execution.

## Local receipt contract

The input envelope is a JSON object with exactly these fields:

- schema: phi369.anc.harbor.snapshot-scan-receipt.draft.v1
- source_commit and source_tree: exact clean study pin and tree.
- archive_sha256: SHA-256 of the canonical review ZIP.
- scanner_name and scanner_version: claimed identifiers, using P1 label syntax.
- scanner_root: source
- files: all 113 claimed scanned file entries, sorted by relative
  Python path under source/, each containing path, bytes and sha256.
  Neither review notices nor extra/missing files are allowed.
- graph_batch_sha256: SHA-256 of the exact supplied graph JSON bytes.
- excluded_relationships: explicit list of claims, each with task_id,
  relationship and reason; an empty list is a claim, not verified absence.

The separate graph JSON uses the existing clean-graph-batch draft schema,
with all six public task receipts in order, origin EXTERNAL_OPERATOR_SUPPLIED
and consistent scanner version claims. P1 validation checks node definition
metadata against pinned source, root, direction, depth, edges and bounds.
Unresolved claims and truncation are recorded per task, not repaired.

Both JSON inputs are bounded to 512 KiB each and reject duplicate fields.
No external path aliases or expanded scan scope accepted in this draft.
A collaborator must review and normalize any real scanner output; the
contract is not a statement that the service can produce those fields.

## Local invocation

    python -m validation.harbor_clean_snapshot --repo . --out anc-review.zip
    python -m validation.harbor_bridgekeeper --repo . --archive anc-review.zip --receipt scan-receipt.json --graph scan-graph.json

The checker reconstructs the canonical archive from trusted pinned Git
objects and compares exact bytes, then validates claimed scope and graph.
It returns a summary of hashes, counts and held disposition; original
receipts stay local. A valid envelope is only internally consistent.
Neither hashes nor definition metadata prove who produced the receipt,
what the external scanner actually read, whether call edges are true, or
whether dependencies were omitted. Synthetic test fixtures never count as
external evidence.

Next: agree scope and receipt representation with the scanner maintainer,
review licensing and separately authorize a restricted import if supported.
Obtain original independent evidence, inspect provenance and mapping,
and perform local GGUF capacity measurements before any pilot. No change
to existing historical pins, model authority, joint protocol or publication
gates. No funds, settlement, or external publication involved.
