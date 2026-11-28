# ANCHOR Rust Native R3b — experimental raw wire boundary

No network requests by the executable, no signatures, authorization, or real
funds. This is an isolated fixture CLI/library, not a public service.

The existing dependency-free workspace is unchanged except for explicitly
excluding this independent workspace. Direct dependency versions are pinned
(serde 1.0.219, serde_json 1.0.140, RustCrypto sha2 0.10.9).
The candidate lock from run 46127491420 was recovered from both Windows
and Ubuntu artifacts (15256247449 and 15255699761). Identical lock bytes
SHA-256 08227226d5cb1c772fbf6fb55337b3d9ebfd5bacbe26ce6ac225a83e6bb17028;
artifact commit e7aa2ddd409a0f397e4f2b959f4e4fdc3d5333f5 has the same tree
as the R3b merge. Parsed reports match, including native_stricter negative
zero. The lock is now pinned, CI fetches --locked and builds --locked
--offline. Independent vulnerability/license/supply-chain audit and rerun
remain required before runtime adoption. Existing root Cargo.lock remains
valid. CI uses Rust 1.85.0.

Strict recursive serde visitor rejects duplicate decoded keys, including
escaped aliases, limits collection sizes, and requires UTF-8. Exact objects
and types, independently supplied scope and timestamps, and existing typed
mesh validation enforce P2's restricted schema. Missing amount is rejected;
explicit null means unknown. Canonical JSON sorts keys and record collections;
accepted strings are ASCII restricted. Native SHA-256 uses the same domain
separator and canonical bytes as Python. Digests do not authenticate origin,
completeness, or authorize actions. Raw lexical negative zero can be treated
more strictly by serde_json than Python; report this separately. Parser depth
and numeric representation differences outside tested cases are not claimed
equivalent. No RFC 8785 or full arbitrary JSON conformance.

Run from root:

    cargo +1.85.0 fetch --locked --manifest-path crates/anc-evidence-wire/Cargo.toml
    cargo +1.85.0 build --locked --offline --manifest-path crates/anc-evidence-wire/Cargo.toml
    python -m validation.rust_mesh_r3b --binary crates/anc-evidence-wire/target/debug/anc-evidence-wire

Append .exe on Windows. The binary reads a separate bounded local context
file and raw snapshot from stdin. Tests compare exact canonical bytes,
independent digests, all 820 prefix aggregates and work counts; negative
cases include decoded duplicate keys, unknown/missing fields, malformed
UTF-8, wrong types, bounds and independent context mismatch. No performance
claims. R4 relational kernels follow after dependency lock and CI review.
