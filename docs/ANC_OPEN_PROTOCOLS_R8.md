# Operation ANCHOR R8 — offline open protocol interoperability

Prototype only. No protocol conformance certification, live payment,
registry read/write, identity proof, or public reputation publication.
References consulted 2026-11-27:
- https://github.com/x402-foundation/x402/blob/main/specs/x402-specification-v2.md
- https://github.com/x402-foundation/x402/blob/main/specs/schemes/exact/scheme_exact_evm.md
- https://eips.ethereum.org/EIPS/eip-8004

## x402 requirements subset

Normalize a single preselected v2 exact EVM requirements object with
EIP-3009 domain metadata into ANC R1. Strict seven fields, known extra
fields only, optional method default eip3009. All other schemes, methods
and extension fields are intentionally rejected. Only three explicitly
listed test-network identifiers are accepted; this does not assert
facilitator support on any network. No HTTP/header decoder, full envelope
parser, payment payload, EIP-712 verification, token metadata discovery,
quote authentication, transfer authorization or settlement.

Trusted caller supplies network, asset, payer, recipient, domain metadata,
maximum amount, original receipt time, independent deadline and an
operation digest that binds the exact resource and action. These are
fixtures, not authenticated mandates. Timeout is capped locally at 300
seconds and measured from original receipt, not each normalization.
It is an ANC observation expiry, not EIP-3009 validBefore. Canonical
SHA-256 digest binds the selected requirements and version; not a protocol
signature preimage. Result always has quote_verified and authority_granted
false. R1 cannot treat normalization as verification.

## ERC-8004 reference and private evidence index

The ERC-8004 registry reference uses an EVM chain namespace and registry
address; agent ID is represented as a canonical uint256 decimal string in
our own local schema to avoid JavaScript number loss. This is not the
standard's registration or feedback file. Parsing proves no registry
existence, ownership, agent-wallet relationship or authorization.

private_evidence_index produces a salted, domain-separated SHA-256
commitment to separately retained R4 bytes. Use a fresh random private
32-byte salt, retain it with the wire locally. The function does not
verify the wire or its relationship to the agent reference. All flags
remain false. Never auto-publish the index, raw wire, salt or risk score.
Even hashes and registry references may leak correlations. The commitment
is NOT ERC-8004 feedbackHash (which uses Keccak-256 of referenced file
bytes). No feedback value or call data is emitted: R1 risk scores are not
validated reputation ratings. Any future feedback integration needs
independent registry resolution, ownership/submitter policy, privacy
review, correct Keccak hash, and explicit operator consent.

## Run

    python -m unittest -v tests.test_open_protocols_r8 tests.test_economic_contract tests.test_phishield_contract

Synthetic conformance-style tests cover exact requirements binding,
unsupported network/method/version, amount caps, expiry and deterministic
snapshots, malformed references, private commitments and no authority.
No network or optional dependency. Real protocol interoperability
requires version-pinned upstream fixtures and independent review.
MPay vectors and Fuji live validation remain outstanding; this work does
not bypass those gates.
