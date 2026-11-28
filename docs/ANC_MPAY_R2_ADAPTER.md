# Operation ANCHOR R2 — MPay quote evidence (offline prototype)

Status: structural adapter with synthetic fixtures, not a live or verified
MPay integration. Source: [Muse MPay developer documentation](https://musehub.ai/muse/identity/mpay),
consulted 2026-11-27. The current quote documentation describes local chain
43112, HTTP 402, channel vouchers and EIP-3009 authorizations. Older indexed
identity docs describe a different nanoMUSE claim format; this adapter does
not interpret it. Maintainer confirmation and version-pinned fixtures remain
required. No affiliation, endorsement or compatibility guarantee is implied.

## Scope

Accept only the full documented quote-object shape (not HTTP headers or
payment payloads). Compare chain, token, payee, channel contract, operation,
resource and commit against independent local fixture context. Normalize
amount as a positive uint256 decimal string, enforce quote expiry through R1,
and bind all fields via ANC-local canonical SHA-256 JSON. No real payment
data or network access required. Only chain 43112 is accepted; Fuji and
mainnet are rejected regardless of possible future protocol support.

The result is explicitly unverified, with quote_verified and authority_granted
always false. It is an immutable local snapshot with a fresh proposal copy
on each read. A SHA-256 digest of the quote is **not** its EIP-712 quoteId.
The quoteId is checked for shape only. This adapter does not verify EIP-712
hashes, signatures, caller binding, delegation, channel state, asset metadata,
deployment code or settlement. It does not construct vouchers, sign or pay.
Independent context is a fixture, not authenticated policy. The adapter can
reject inconsistencies but cannot establish authenticity or prevent replay.
Do not supply a true quote_verified flag based on its result.

## Tests

Run python -m unittest -v tests.test_mpay_quote_adapter tests.test_economic_contract tests.test_phishield_contract

Synthetic quotes deliberately do not claim valid cryptographic signatures.
Tests cover field substitution, chain restriction, amount and expiry,
context binding, exact shape, deterministic digests, and the R1 denial
when quote verification is absent.

## Next

Request a pinned release/commit and maintainer-provided redacted 402 vectors,
including quoteId recomputation and negative vectors. Agree on the expected
operation grammar, optional/null metadata, payer semantics (owner versus
delegated signer), quote lifecycle and actual deployment trust roots.
Use a standard Ethereum library for EIP-712/Keccak, not custom crypto.
Only then consider an independently authenticated read-only verifier.
R3 may proceed independently as a synthetic simulation laboratory.
