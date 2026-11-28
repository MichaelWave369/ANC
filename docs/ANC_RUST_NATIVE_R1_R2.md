# ANCHOR Rust Native R1/R2 — initial typed mesh foundation

Experimental dependency-free native workspace; Python P2/P3 remains the
reference. No runtime adoption, wallet, signing, authorization, settlement,
network access, FFI, WASM, or actual funds. No changes to adjacent repos.

## Structure

- anc-core: bounded 3-level pocket address types, canonical positive
  uint256 amount parser, exact totals and signed net formatting.
- anc-pocket-mesh: sparse typed report aggregation using BTreeMap;
  independent typed scope, coverage, causal times, unique event IDs and
  source reference/digest shape checks. No JSON ingestion or hash parity
  yet; this is NOT a full P2 wire implementation. Trusted local fixture
  caller supplies context. No signature or source verification.

Use 10 little-endian base-10^9 limbs (90 decimal digits); the maximum
4096 uint256 total is below 2^268, which fits comfortably. Checked
addition reports overflow instead of truncating. Decimal input is checked
against the exact uint256 maximum; unknown amount is Option::None.
Totals may exceed uint256. No unsafe code or third-party crates. The
fixed bound is specific to the existing 4096-event contract, not a
general arbitrary-precision arithmetic engine.

## Run

    cargo +1.85.0 test --workspace --locked --offline

CI tests Ubuntu and Windows. The lockfile describes only local packages;
no compiler is bundled. Tests reproduce P3's small fixture, address-space
census, malformed input, full scope and maximum aggregate. This is a
shared hand-transcribed fixture, not independent Python/Rust automated
parity. R3 must add cross-language JSON fixture exchange, strict duplicate
key handling, P2 canonicalization/domain-separated hash parity, all-prefix
oracle comparisons and rejection parity. Use trusted maintained libraries
for cryptographic hashes; do not invent crypto. The present crate exposes
typed inputs only and cannot consume P2 wire directly.

P3 Python continues to run independently. No claim that native execution
is faster or saves memory until matched cold/warm benchmarks including
conversion costs. Subsequent native stages: relational kernels, Keyhole,
evidence verifier, Python/WASM bindings and reviewed PhiOS integration.
