# Keyhole Projection S3 — browser worker

S2 PR #55 merged 56e1a52edf29af4125fd37534bbb3ca1ab74da14, all 36 workflows passed.
Artifact 15325685216, run 46298802972, tested commit
a753526a2a47b4b51fe123e2e3f066a13fe65f26, tested tree e3b71e1b610b723a05e9efdf4b6f2580f8a58d47
matches merged tree. report.json SHA256
ae1246af37eb07b214ceb3a59b42edb6bf3b5cbe1c93b40c4b5583ffcf7d5fe9.
192 timed calls and 72 fresh memory processes, all paired hashes match,
three locks and six historical full-report digests reproduced.
Release Rust full vs one-prefix median wall ms:
9 events 14.036 vs 0.269; 369 events 17.884 vs 2.747;
4096 events 49.740 vs 30.117. At 4096 events Rust observed median peak
RSS increase 12763136 vs 12754944 bytes; no meaningful large-scale
peak reduction established. Linux shared runner, synthetic fixture,
approximate current RSS sampling, not universal performance evidence.
Python full vs one-prefix 134.368 vs 84.359 ms at 4096 events.
Future optimization may target full input validation/mesh construction.

S3 adds analyze_projection to WASM and analyzeProjection to direct,
worker and integrity-pinned worker interfaces. Dedicated projection
version phi369.anc.wasm.s3.v1; full snapshot/relations method and report
versions retained. New JS and WASM must be paired; worker init protocol
now returns both version fields; old module pins cannot be reused.
Existing R8c integration version describes unchanged integrity and
lifecycle contract, not projection capability. No automatic network
acquisition or fallback. Query uses 1–27 distinct canonical prefixes
as ASCII LF-delimited bytes <=296, no empty or wildcard. Client
copies caller buffers, rejects busy/closed before copying, validates
exact requested row set and false authority flags, retains timeout and
abort semantics. Rust validates complete input and query again.
No authorization or privacy guarantee from projection alone.

Real Chromium acceptance: seven existing fixture families, three
selections each (21 comparisons) against full Python reference rows,
including max uint256 and unscoped/unknown values. Initialize with
independent test pin, then disable network; zero observed requests
during warm offline operation. Exercise malformed requests, rejection
recovery, copied query, busy, abort and legacy full report. Run R8c
integrity lifecycle tests again on the rebuilt binary; existing R8a/b/c
workflows remain in place. Old artifact digests remain historical,
not pins for new code. No cold-start offline or hostile-code sandbox
claim. CI pending, no new dependencies or financial authority.
S4 permissioned PhiOS projection next after validation.
