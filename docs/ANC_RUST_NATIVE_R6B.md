# ANCHOR Rust Native R6b — bound signature only

## R6a lock gate

Artifacts 15272818391 and 15272614086, workflow 46169539376:
byte-identical Cargo.lock SHA-256
d80fba045293afc78379a566c70745774095bf32d5f56babb87d6f3d2db5cb32.
Git blob c1ad97e5f4208942fc9f54b70d86c48b273ad014; tested commit
64659f874eacb679f33e3f9d5c87816e9ea04769 tree matches R6a main merge.
Equivalent parsed reports: two positive controls and 12 negative cases.
Pin exact lock; R6a CI no longer generates one. Security/license review
is still outstanding.

## Boundary

Separate anc-evidence workspace uses anc-signature, anc-core, pinned
serde_json and sha2. Verify canonical ASCII signed envelope, exact
fields, verifier-owned expected issuer/audience/key ID and public key,
revocation, integer epoch outer validity and key lifetime. Independently
validate canonical proposal bytes and hash them using Python R1's
undomained SHA-256; bind both advisory digest and nested risk request ID.
Reject authority fields other than false. Check exact signature.
Risk scores and signal count have structural/range checks only.
The result is BoundSignature, not VerifiedEvidence. No signing API,
wallet, network, replay acceptance or execution authority.

Canonical byte equality rejects duplicate keys even if the JSON parser
would otherwise overwrite them. This is a restricted ASCII profile using
native JSON serialization with explicit key sorting; Python and Rust
may differ in float/exponent spellings or ASCII escaping. Fail closed,
no universal Python canonical encoding parity claim. The independent
proposal input is canonical bytes, rather than Python's Mapping.
Clock input is integer seconds; not full Python datetime parity.
Trusted configuration is a typed caller-owned input; local CLI fixture
files are not an authenticated config service.

Nested risk enum validation, timestamp parsing, nested lifetime checks,
clock skew, persistent replay and full R4 parity are R6c work.
A valid signature over an invalid risk timestamp is intentionally a
positive binding-only control but fails Python's full verifier. Repeating
a signature can pass binding-only; never treat it as acceptance.

28 negative fixture cases, three binding-only positive controls using
actual Python R4 signer and reference verifier, fixed public test key.
CI Windows/Linux. New integrated workspace needs candidate lock generation;
compare/pin its lock separately before adoption. Existing signature lock
and root offline workspace remain unchanged by integration dependencies.
No compiler in authoring environment; CI is the execution gate.

    cargo +1.85.0 generate-lockfile --manifest-path crates/anc-evidence/Cargo.toml
    cargo +1.85.0 build --locked --manifest-path crates/anc-evidence/Cargo.toml
    python -m validation.rust_evidence_r6b --binary crates/anc-evidence/target/debug/anc-evidence

No runtime adoption or real funds before remaining gates and audit.
