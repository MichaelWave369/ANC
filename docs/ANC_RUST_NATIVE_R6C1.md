# ANCHOR Rust Native R6c1 — nested semantics (not replay acceptance)

R6b artifacts 15274106211 (Windows) and 15272999774 (Ubuntu), workflow
46171916105, have identical locks and equivalent parsed reports (28
rejections, three binding-only controls). Tested commit
082d9540ca338ac6eac2e2cc7403dba6f5922090 has the merged source tree.
Exact lock SHA-256 543f6f5971b2335a78429cb950fb0cd78ae4480c2dee5b6aeb4e7c2e398cd46b,
Git blob 82be9147195ab38bcb3db30663e2eef4fc90a289, now pinned. Remove
candidate lock generation from R6b CI. Independent security/license
audit still outstanding.

R6c1 adds nested posture/action/face allowlists, UTC calendar validation,
advisory lifetime <=120 seconds, clock skew <=5 seconds, observation
<=signed issuance+1 second, expiry strictly after now, and signed
expiry <=risk expiry. Reuses bind() including proposal expiry, exact
signature and trust configuration. All time calculations use integer
microseconds; caller clock is integer seconds. Native ISO profile is
deliberately narrower than Python: 1970..9999, explicit UTC Z or
+00:00, T separator, optional 1..6 fractional digits, no leap seconds.
Gregorian leap years checked. Offsets other than UTC are rejected even
if Python accepts them. Canonical JSON float profile remains restricted.

ValidatedAdvisory is privately constructed after these checks. It is
not a durable acceptance receipt. Both full_verifier and replay_checked
remain false; authority always false. Valid repeat is deliberately
permitted at this pre-acceptance stage. Hostile or quarantined advice
may be valid evidence without granting permission. Existing R6b API
and fixture CLI remain unchanged; new example runs semantics.

CI compares 45 vectors with the actual Python R4 verifier using fresh
in-memory replay stores for each comparison, including all enum values,
nested invalid lifetimes, calendar errors, exact boundaries, fractions
and stricter UTC offset handling. Native calendar unit test. No new
third-party dependencies or unpinned integration lock. Run:
    cargo +1.85.0 test --locked --manifest-path crates/anc-evidence/Cargo.toml
    cargo +1.85.0 build --locked --manifest-path crates/anc-evidence/Cargo.toml --example semantics_conformance
    python -m validation.rust_evidence_r6c1 --binary crates/anc-evidence/target/debug/examples/semantics_conformance

R6c2: durable SQLite replay journal with atomic nonce and proposal
uniqueness across rotation, persistence/reopen/concurrency/failure
tests and independently pinned dependencies. Do not treat any R6c1
result as accepted evidence until that boundary is implemented and
reviewed. No live funds, policy, runtime integration or authority.
