# ANCHOR Rust Native R6c2 — local durable replay

R6c1 merged with all 23 workflows green. This isolated crate composes
the restricted R6c1 validation pipeline with SQLite, via rusqlite
0.32.1 bundled and a separate candidate lock. Existing evidence,
signature and root dependency locks are unchanged. The combined
resolution must be reviewed and pinned after matching platform
artifacts; local compilation not performed by author. Independent
dependency/security/license review remains outstanding.

## Local acceptance contract

Caller supplies independent trusted proposal bytes, trust configuration,
captured integer UTC clock and a trusted local database path. No key
lookup or trust from wire. Validate signature, binding and nested
semantics before starting the claim transaction. Use SQLite BEGIN
IMMEDIATE, recheck exact known schema/no table triggers, parameterized
INSERT and commit. Return private AcceptedEvidence only after commit.
Nonce uniqueness (issuer,nonce), proposal uniqueness
(issuer,audience,proposal_digest), independent of key rotation.
Duplicates and all storage errors fail closed. No authority, wallet,
payment execution or signing API.

Use the identical anc_evidence_seen table schema as Python R4.
Explicit initialization only; open_existing never creates a missing
file/table. Compatible existing rows are preserved. In-memory special
path rejected; configure synchronous FULL and reject nonpersistent
journal modes. Strict known DDL profile rejects altered schema, even
some semantically equivalent DDL. Database path, filesystem and schema
administration must remain trusted. No fallback to a new journal.
Store errors do not imply that a commit was definitely absent.
If commit succeeds but process dies before returning, retry rejects;
no receipt recovery API. No automatic pruning, migration, backup
rollback defense, distributed replay, power-loss certification or
payment idempotency. Clock captured by caller, not resampled after
lock wait. Require production clock/expiry policy and independent
authority at execution. SQLite locking must be supported by local
filesystem. No claim of full Python input-domain parity: inherited
restricted UTC/ASCII float profile and integer caller clock.

## CI

Native unit test for ephemeral paths and 18 named Python harness
scenarios per platform: missing file, reference field parity, reopen,
preserved history, rotation nonce/proposal replay, audience and issuer
domains, both cross-language directions, invalid evidence nonconsumption,
two native subprocesses, mixed Python/native concurrency, weaker schema,
trigger, missing table, corrupt DB and directory failure.
Actual Python signing/verifier used with public fixture-only keys.
No real funds or production integration. Reports include commit and
candidate Cargo.lock. Run:
    cargo +1.85.0 generate-lockfile --manifest-path crates/anc-replay/Cargo.toml
    cargo +1.85.0 test --locked --manifest-path crates/anc-replay/Cargo.toml
    cargo +1.85.0 build --locked --manifest-path crates/anc-replay/Cargo.toml
    python -m validation.rust_replay_r6c2 --binary crates/anc-replay/target/debug/anc-replay

Append .exe on Windows. Next R6c3: pin combined lock, verify actual
artifact outputs, harden storage/clock assumptions and review before
R7 Python bindings. No runtime adoption pending independent audit.
