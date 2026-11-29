# ANCHOR collaboration notes — Muse / MPay

A proposed technical collaboration, not an existing agreement or a request
for keys, funds, proprietary source, or access. No message has been sent.

ANC aims to provide optional local risk evidence and reconciliation support
for autonomous economic workflows, without custody or mandatory ANC tokens.
Muse retains its own identity, delegation and settlement authority.
Agentora retains its own operator decisions.

Useful review entry points:
- [R1 economic contract](ANC_ECONOMIC_R1_CONTRACT.md)
- [R2 MPay structural adapter](ANC_MPAY_R2_ADAPTER.md)
- [R4 signed evidence](ANC_SIGNED_R4_EVIDENCE.md)
- [R7a local token experiments](ANC_LOCAL_TOKEN_R7A.md)
- [R7b Fuji observation](ANC_FUJI_R7B_OBSERVER.md)
- [R8 open protocol adapters](ANC_OPEN_PROTOCOLS_R8.md)
- [R9 reproducibility and remaining gates](ANC_ANCHOR_R9_VALIDATION.md)
- [Agentora R5 PR](https://github.com/MichaelWave369/Agentora/pull/177)

Native convergence review:
- [Architecture, performance and reproduction package](ANC_RUST_NATIVE_R9D.md)
- [Machine-readable evidence index](evidence/native-convergence-r9d.json)
- [PhiOS read-only observation service](https://github.com/MichaelWave369/PhiOS/pull/453)

The first joint exercise remains protocol conformance, not payment execution.
Native computations are optional and nonauthorizing; no mandatory token.

Requested non-sensitive conformance material:
1. Pinned MPay spec version/commit and supported chain/asset/rail matrix.
2. Synthetic or redacted quote, EIP-712 digest/signature, delegation and
   receipt vectors including expired, substituted, replayed and malformed
   examples. Public test-only addresses and throwaway keys only if already
   intentionally published as fixtures. Never share private production keys.
3. Explicit quote/operation grammar, payer and signer semantics, verification
   rules, deployment trust roots, testnet genesis evidence, receipt identity,
   retry, revocation and reconciliation behavior.

Suggested first joint exercise: compare the offline structural adapter against
maintainer-approved vectors, identify mismatches, then agree on a read-only
verification boundary. Only after review, consider isolated testnet smoke
tests with independently obtained pins and public test transactions.

No change to Muse infrastructure is proposed. No ANC token is necessary.
