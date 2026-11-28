# Operation ANCHOR R1 — economic advisory boundary

**Experimental, local, simulation-only.** ANC is not a deployed token, payment
processor, wallet, escrow, facilitator or permission authority. This milestone
extends the existing [PhiShield R1 contract](ANC_PHISHIELD_R1_CONTRACT.md) without
changing its schema or requiring ANC ownership. No external service is contacted.

## Proposed interoperability

Muse/MPay and Avalanche retain their identity, delegation and settlement
responsibilities; x402 is a separate prospective adapter. Agentora could
present proposals and approvals. ANC offers bounded risk evidence to an
independent policy engine. No integration or endorsement by external maintainers
is claimed. An adapter must verify the actual protocol/version and its signed
quote, asset, chain, expiry and delegation before normalizing a proposal.

## Contract

The strict proposal schema `phi369.anc.economic.proposal.v1` contains
`schema, request_id, rail, chain, asset, payer, payee, amount_atomic,
quote_digest, operation_digest, expires_at`. Rails are simulation/mpay/x402
labels only. Identifiers are bounded ASCII opaque strings, not verified
addresses or CAIP identifiers. Amount is a positive canonical decimal string
in atomic units, bounded by uint256; asset decimals are outside this contract.
Expiry is a UTC Unix integer second. Digests are lowercase SHA-256 hex;
the trusted adapter must define the quote/operation preimages. Canonical
proposal digest is SHA-256 of sorted-key, compact ASCII JSON. This is an
ANC-local format, not a protocol signing preimage.

The economic advisory carries exactly schema, proposal_digest, risk
(the existing ANC PhiShield R1 envelope scoped to pre_service with the
proposal digest as request_id), and authority_granted=false.
The nested advisory's own TTL (max 120 seconds) and proposal expiry both
apply. No raw prompts, addresses, amounts or credentials are forwarded in
the advisory. Digests may still be correlatable or guessable; do not publish
them on-chain or claim anonymity.

## Threat model and hard boundaries

| Threat | R1 response | Outstanding production requirement |
| --- | --- | --- |
| Quote/recipient/chain/asset/amount substitution | Digest mismatch denied | Independently verify signed canonical quote |
| Prompt injection | Existing ANC signals can force review/deny | Measure bypasses and false positives |
| Expired quote or advisory | Deny | Trusted clock, revocation |
| Forged authority or missing prerequisites | Deny in reference screen | Authenticate producer, policy, and consent |
| Duplicate/replayed payment | Deny if independent freshness absent | Durable atomic nonce/intent store, idempotent reconciliation |
| Parallel overspend | Deny if independent reservation absent | Transactional budget reservation; signer enforcement |
| Fabricated clean advisory | Not prevented by unsigned schema | Authenticated channel, signed attestations, trust roots |
| False delivery/provenance, collusion | Not measured in R1 | Verifiable receipts, adversarial simulation |

The reference screen returns deny/review/candidate, all non-authoritative.
Its five boolean fixtures (authority, consent, reservation, freshness, quote
verification) must never come from untrusted input. They stand for external
checks **not implemented here**. Even a candidate cannot sign or broadcast.
The trusted caller associates detector input with the proposal; hashing alone
does not establish what text or intent was actually evaluated. No custody,
keys, RPC, smart contracts, native coin or real funds. The 12-face economic
model is deferred until a reproducible evaluation design exists.

## Validation and roadmap

Run `python -m unittest -v tests.test_economic_contract tests.test_phishield_contract`.
R2: obtain maintainer-approved MPay version and sample redacted quotes;
read-only adapter/conformance fixtures. R3: deterministic simulation of
collusion, replay and overspend. R4: authenticated evidence and replay controls.
R5: Agentora integration. R6/R7: isolated local chain then Fuji testnet only,
subject to external protocol compatibility and independent security review.
R8/R9: optional x402/agent trust adapters and external validation.
