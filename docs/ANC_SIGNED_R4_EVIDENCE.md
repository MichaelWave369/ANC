# Operation ANCHOR R4 — signed economic evidence

Experimental local verifier, not a deployed trust service, payment signer,
or authority. R1/R2/R3 remain unchanged. Uses Ed25519 from Python
cryptography, not bespoke crypto. Install the optional R4 dependency with
`python -m pip install -r requirements-r4.txt`.

## Wire and trust boundary

Bytes are canonical Python JSON (sorted keys, compact separators, ASCII
escapes, finite numbers). Exact reserialization is required; duplicate keys,
alternate spellings and extra fields are rejected. This is a Python reference
encoding, **not** RFC 8785, EIP-712, MPay or a cross-language standard.
The Ed25519 preimage is ASCII domain phi369.anc.economic.signed.v1 followed
by a zero byte and the canonical body. Envelope has body and lowercase
128-hex signature. Body fields: schema, issuer, key_id, audience, nonce
(32 lowercase hex characters), issued_at/expires_at (UTC integer seconds),
and the R1 advisory. Wire limit 16 KiB. Signed lifetime <=120 seconds,
also bounded by nested advisory and quote expiry. Issuer generates unique
unpredictable 128-bit nonces, e.g. secrets.token_hex(16). Trusted clock
required; no future-issued messages accepted.

Verifier owns trust map keyed by (issuer,key_id) with Ed25519 public key,
validity window and revocation flag. Both issuance and verification must be
within key lifetime; expiry cannot outlast key validity. Rotation uses a
new key ID, overlapping windows if desired. Revocation rejects that key
even for previously issued but unconsumed evidence. No discovery of keys
from sender input, no private key storage, no automatic trust synchronization
or revocation distribution. Expected issuer and audience come from the
consumer, not the message. Key provisioning and transport are out of scope.

The verifier checks canonical wire, identity, key trust, signature and exact
R1 proposal binding before consuming a nonce and returning an immutable
summary. Signature authenticates the signer, not the truth of risk signals
or the legitimacy of the payment. VerifiedEvidence.authority_granted is
always false. No conversion to R1 quote_verified or consent flags.

## Replay and lifecycle limitations

SQLite journal atomically accepts each (issuer,nonce) and each
(issuer,audience,proposal_digest) only once across key rotations. Use a
single trusted persistent file across local verifier processes. Duplicates
are rejected even after restart. No automatic retention/pruning. This
strict one-shot evidence design deliberately requires a new proposal for
reassessment; a crash after consumption can lose the result, and no
receipt recovery API exists yet. Database errors fail closed by raising.
No distributed replay prevention, filesystem rollback defense, cross-issuer
deduplication or payment replay protection. Independent policy and signer
must enforce all spending conditions, current revocation, and idempotency.

## Validation

`python -m unittest -v tests.test_signed_evidence`

Tests exercise tampering, wrong key, wrong audience, validity windows,
revocation/rotation, proposal substitution, nonce and proposal replay,
canonical wire bounds, reopen, concurrent acceptance and storage failure.
Generated ephemeral keys only. R4 has no network calls, wallets, custody,
on-chain integration or actual funds. Independent security review required.
