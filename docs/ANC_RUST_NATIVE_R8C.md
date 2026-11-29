# ANCHOR Rust Native R8c — verified browser integration

R8b PR #49 merged b9f6ebf6bb46f90212ee772b50dad4c162f25d80,
all 30 workflows green. Run 46202438122 artifact 15286102603, tested
commit 122dd93e335a722840c9eee477f9284fe76d6aba, source tree
71e6272f4f71fd70eafb0fe9ac553073e3f9d53b matches merged main.
Seven paired reference reports, nine browser lifecycle/input checks,
zero observed requests after offline transition, CSP negative rejected,
corrupt module and timeout rejected. 342851-byte WASM SHA-256
4afec57b875f2c5070de9200efe47a9fe00abf6a881647185c5cbd3e505f705d
matches receipt and R8a artifact. Lock SHA-256
8ffdd04d107d7c3c5cba01bfa41b20716deedfab895afe8ef46bf71fd00f8557
matches R8a. Matching two build artifacts is not a general reproducible
build or security audit claim.

## Supported opt-in host integration

    import {createVerifiedWorkerEngine} from "./verified_engine.mjs";
    const controller = new AbortController();
    const engine = await createVerifiedWorkerEngine(wasmBytes, {
        expectedSha256: independentlyPinnedDigest,
        signal: controller.signal,
        timeoutMs: 30000,
    });
    try {
        const report = await engine.analyzeSnapshot(wireBytes, contextBytes);
    } finally {
        engine.close();
    }

The host supplies exact module bytes and an independent trusted lowercase
SHA-256 pin, e.g. from a separately reviewed release manifest. Do not
derive the expected digest from untrusted downloaded bytes. The wrapper
copies before asynchronous hashing and only instantiates matching bytes.
Web Crypto requires a secure context; absence fails closed. Module
integrity does not authenticate JS glue, worker scripts, origin, release
publisher, or report truth; host must pin/review those separately.
No download, network fallback, execution authority or credentials.
Hashing itself is not cancellable; abort is checked before and after it.
Timeout applies to worker requests, not hashing; browser timers are
not hard real-time guarantees. AbortSignal lifetime cancels initialization,
in-flight request and subsequent requests by terminating the worker.
Explicit close is idempotent; a new instance is required after abort.
Existing R8b factory stays backward compatible with optional signal.
No React dependency; use per-mount controller and close/abort on unmount.
No offline cold-start or production deployment claim.

New real Chromium workflow on pinned Ubuntu 24.04 and Playwright 1.51.0
checks 15 named integrity/lifecycle scenarios and exact reference reports.
Preserve all R8a/R8b workflows. No new Rust or JS dependencies. CI pending;
independent security review remains necessary. Next R9a controlled
release-build Python/Rust performance measurements before PhiOS adoption.
