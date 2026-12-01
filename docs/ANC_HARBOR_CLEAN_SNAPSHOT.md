# HARBOR — clean snapshot qualification

#78 merged 29ee06c974c1fa5e4a683d2c26134b6b3f06de47; its head
73ee453e203f5a7a8272b40d3e7182743ac2f150 had 59/59 successful
pull-request workflow runs. Native model execution remains unverified.

This milestone creates a deterministic local review ZIP from the
existing clean study pin 9a074bf23a3edd7df1584c4c1d07ff3d43b5216e,
tree 90a5384b1f123e2a8b2de91288137a929d3c4eb2. It is a study-corpus
snapshot, not an installable distribution or a full repository export.

- source/: exact 113 Python files, 511322 source bytes, relative paths
  preserved. The scanner input root is source/ only.
- review/: original pinned LICENSE and LICENSE_HISTORY.md, plus a
  manifest with source identity, scope, per-entry sizes and SHA-256.
- No Git metadata, working-tree material, benchmark exclusions, model
  weights, private outputs, or external graph receipts are included.
- No archive upload or network import occurs in this tool or its CI.
- Historical attribution is retained in the rights notice; review is
  still required before any external distribution.

From a full trusted ANC checkout, using Python 3.11+ and Git:

    python -m validation.harbor_clean_snapshot --repo . --out anc-review.zip
    python -m validation.harbor_clean_snapshot --repo . --verify anc-review.zip

Use a new output path in a trusted local directory. Existing files
are not overwritten. Verify reconstructs canonical bytes from the
pinned Git objects, never extracts an untrusted archive, and rejects
any byte mismatch. The stored ZIP uses fixed entry ordering, timestamps,
permissions and no compression. Its digest is an integrity commitment,
not a signature or independent source attestation.

Review the archive and manifest before any separately authorized
GitPorch import. The clean corpus is a restricted scan candidate;
the two notices are not model context or scanner input. A future
GitPorch/MuseHub receipt must identify this exact source pin and
archive digest, scanner version, effective file scope, mapping,
excluded and unresolved relationships. Do not substitute an import
of the original repository or silently expand the scope. Neither
external service behavior nor graph equivalence is established by
local ZIP verification. No publication or joint study approval.

CI exercises the pinned corpus, deterministic reconstruction, negative
path and tamper cases on Linux and Windows, with no archive upload.
Next gates: reviewed local archive and rights scope, explicitly
authorized external snapshot-only import if supported, independent
receipt verification, real local GGUF census, and joint study freeze.
