# Operation ANCHOR — Native Convergence (R9d)

## Status and scope

Experimental local computational foundation. Not a deployed cryptocurrency,
payment processor, fraud detector, production security product, or
authorization service. No funds, credentials, remote requests, account
requirement or token required for the observation path. Original ANC
simulations and earlier research attribution remain intact.

Baseline: ANC cfa485ffa5a1be87e8e35bf1ed4486c7e1e08e6c (33 green workflows), PhiOS PR
[#453](https://github.com/MichaelWave369/PhiOS/pull/453) merged
11ee2bd90f35c0bc51841e5553bc67eb1b560fb3; dedicated integration and
qualification workflows green. R9d reproduction workflow is new and
must pass before closing the native milestone.

## Architecture and boundaries

    caller-owned observations + independent context
        -> bounded P2 parsing, coverage and canonical digest
        -> sparse Pocket Mesh / directed relational graph
        -> exact report, unknown coverage explicit
        -> Python reference | native PyO3 | WebAssembly worker
        -> independent host permission and evidence review

The diagram is a conceptual flow. PhiOS admission checks the Mandala
ceiling AND explicit grant BEFORE backend import/invocation.
It returns an unpromoted report bound to request/output hashes.
Report hashes are not signatures, truth guarantees or runtime
attestations. The trusted in-process service is not an OS sandbox,
native kernel integration, daemon, or production deployment.

Independent economic evidence interfaces and local replay experiments
are separate from this computational observation path. ANC cannot
grant payment authority. MPay, x402 and local EVM experiments do not
establish real settlement or interoperability with a deployed service.

## Native milestones

| Stage | Evidence and implementation |
|---|---|
| R1–R2 | [Shared exact types and sparse mesh](ANC_RUST_NATIVE_R1_R2.md) |
| R3 | [Typed parity](ANC_RUST_NATIVE_R3A.md), [strict wire parity](ANC_RUST_NATIVE_R3B.md) |
| R4 | [Graph kernel](ANC_RUST_NATIVE_R4A.md), [independent relational reference](ANC_RUST_NATIVE_R4B.md) |
| R5 | [Keyhole findings](ANC_KEYHOLE_R5_FINDINGS.md); no superiority claim |
| R6 | [Signature](ANC_RUST_NATIVE_R6A.md), [binding](ANC_RUST_NATIVE_R6B.md), [semantics](ANC_RUST_NATIVE_R6C1.md), [replay](ANC_RUST_NATIVE_R6C2.md), [claim-time check](ANC_RUST_NATIVE_R6C3.md) |
| R7 | [Python binding](ANC_RUST_NATIVE_R7A.md), [relations](ANC_RUST_NATIVE_R7B.md), [explicit backend](ANC_RUST_NATIVE_R7C.md) |
| R8 | [WASM](ANC_RUST_NATIVE_R8A.md), [browser worker](ANC_RUST_NATIVE_R8B.md), [verified initialization](ANC_RUST_NATIVE_R8C.md) |
| R9 | [Controlled builds](ANC_RUST_NATIVE_R9A.md), [phase/RSS findings](ANC_RUST_NATIVE_R9B.md), [PhiOS service](https://github.com/MichaelWave369/PhiOS/blob/11ee2bd90f35c0bc51841e5553bc67eb1b560fb3/docs/PHIOS_ANC_R9C_OBSERVATION.md), this package |

## Reproduction and evidence

The [machine-readable evidence index](evidence/native-convergence-r9d.json)
records seven CI report artifact hashes, three pinned dependency locks,
and six deterministic full-report digests. The six hashes agree across
both R9a platform artifacts, R9b profiling and PhiOS R9c acceptance.
R9c compared six Python/Rust report pairs and rejected two invalid
snapshots. Tested PhiOS commit 01e2dfad0738c98406665e1f641b2430d8ece47d
has tree 0b4e6f769a5034997dbefa00bc4ddee4c9f86081; merged tree is
4d08a598546ddd5b4b222b23cfb565531bc3f4. Full trees differ. The five
integration files and Mandala authority contract were fetched at both
commits and have equal returned contents; no full-tree equivalence claim.
Historical artifacts may expire; the index is not a substitute for them.

From the ANC root with Python 3.11+:

    python -m validation.native_convergence_r9d --backend python

For native reproduction, install maturin 1.8.3, Rust 1.85.0 and fetch
locked dependencies; then build and install the release wheel:

    cargo +1.85.0 fetch --locked --manifest-path crates/anc-python/Cargo.toml
    python -m maturin build --release --locked --offline --manifest-path crates/anc-python/Cargo.toml --out build/r9d-wheel
    python -m pip install --no-deps --no-index --find-links build/r9d-wheel anc-native==0.1.0
    python -m validation.native_convergence_r9d --backend rust

Use an isolated virtual environment and select Rust 1.85.0 for maturin.
The reproduction command checks all six reports, false authority flags
and LF-normalized lock hashes. To additionally check historical report
bytes, download the seven listed artifacts into a directory named by
artifact ID as github-actions-artifact-ID.zip and pass --artifacts DIR.
The checker reads only the indexed bounded report entries, never extracts
archives. It compares report hashes and historical report rows; no
historical binary rebuild, GitHub authentication or audit is implied.
Fresh CI runs the Python and Rust paths without historical ZIPs.

## Measured results, including negative findings

R7c debug-wheel results favored Python. R9a controlled release build
(576 timed calls) found 2.74x Linux and 1.99x Windows speedup on the
4096-event snapshot only, mixed small and relational results. R9b
observed large report materialization/serialization costs; memory
high-water increases were inconclusive. Do not claim equal memory
or universal native speed superiority. No automatic backend switching.
The 342851-byte WASM artifact hash matched across R8a/b/c. Browser
tests passed offline after initialization, restrictive CSP, and
integrity/lifecycle checks. No offline cold-start or publisher/JS
authenticity claim. No production performance or security certification.

## Independent collaboration and next research

See [Muse/MPay collaboration](ANCHOR_COLLABORATION.md). First request
maintainer-approved pinned specifications and synthetic/redacted vectors,
compare read-only adapter outputs, and agree on trust and authorization
boundaries. No actual communication, permission or integration assumed.
Never request production keys, wallet access or live funds.

Recommended follow-on research: scoped report projection (explicit
coverage and digest semantics), independently sampled current RSS,
graph validation/traversal overhead, hostile-code isolation and
independent audit, then protocol-specific testnet review with public
test data. Preserve complete-report compatibility and negative results.
No promotion to production or live settlement is part of R9d.
