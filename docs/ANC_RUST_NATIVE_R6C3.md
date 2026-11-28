# ANCHOR Rust Native R6c3 — pinned replay and claim-time hardening

R6c2 PR #43 head 491a6411b022102329052685723a51563af15917,
merged 28748abb07a61f48ccc7de9227ccf97e18294ad2, all 24 workflows
green. Run 46182688425 artifacts 15278570335 (Ubuntu) and
15278019699 (Windows) contain identical parsed reports (18 cases)
and byte-identical Cargo.lock. Tested commit
1ee4ecb6aeb6da54028a8994fc0a839a9cb6bc1c matches merged tree
3ae7cc51b5769f1b1964526abea52f37dadd06e8.
Replay lock SHA-256 edb18e7c2bdefa3a17176d4126e0bbad04ef5574e8015bfde348b99faf43c0a0,
Git blob 0fdf5aaf023fca6a19d712c31af3db9c7233eedc, 70 packages.
Pin exact artifact bytes and eliminate candidate lock generation.
Other workspaces remain unchanged. Not an independent dependency audit;
bundled SQLite and transitive dependencies require security/license review.

## Claim-time clock

New accept_with_clock validates before taking the writer lock, checks
schema and durability again inside the transaction, samples a trusted
caller-owned UTC integer clock callback and reruns the full restricted
validation with that sample. Reject regression relative to initial time,
callback error, expired proposal/key/advisory, and all storage errors
without a success receipt. Reuse the same immutable wire, proposal
and trusted key configuration. Callback must be bounded, non-reentrant
and independent of input wire. Key trust snapshot is not refreshed
during claim; external revocation policy remains required.
Legacy accept remains a captured-time compatibility fixture, implemented
via a constant callback, and must not be mistaken for fresh clock
checking. Fixture CLI claim_now is a test-only trusted config value,
not a production clock. Recheck at claim, not a guarantee of validity
at transaction commit or subsequent execution; no production clock
authentication, subsecond caller clock or rollback protection.

Recheck persistent journal mode and synchronous FULL or stronger
inside each claim. Trusted DB path/schema/OS/filesystem assumptions
remain. No new dependencies. Native in-memory durability negative
test and 23 named scenarios per platform: original 18 replay cases
plus expired claim time, clock regression, unavailable clock,
last valid integer second, and actual writer lock contention with
a subsequent retry. On contention, five-second busy timeout remains;
no fallback to another database. Retain original R6c2 workflow and
test harness, use same pinned lock across both suites.

No real funds, policy authority, distributed replay, rollback defense,
power-loss certification, or payment idempotency. No runtime adoption
pending independent review. Next R7a: non-authorizing Python binding
for a bounded read-only native computation, before exposing any
persistent evidence acceptance API.
