# ANCHOR Rust Native R8b — browser worker and pinned WASM

R8a merged e45f68b68974d4c3756f622f4d76196e4c9ad2b6; 29 workflows green.
Artifact 15284577048 from run 46198202547: seven paired fixtures,
15 rejections, second initialization rejected, non-authority flags false.
Tested commit 2b113d415a2e0a26866b9c364a8961db0f2555e5, tree
571aa94279699b5a24410f2ae8dc4ffccddc9ff9 matches merged PR.
Cargo.lock 34 packages, 7209 bytes, SHA-256
8ffdd04d107d7c3c5cba01bfa41b20716deedfab895afe8ef46bf71fd00f8557,
Git blob 8de1fdf56613bf8f4510a0e8dbeccce941ab0911. Pin exact artifact
bytes, remove resolution from R8a/R8b. WASM 342851 bytes, SHA-256
4afec57b875f2c5070de9200efe47a9fe00abf6a881647185c5cbd3e505f705d
matches build receipt. Single artifact, not a reproducible binary claim.

    import {createWorkerEngine} from "./worker_client.mjs";
    const engine = await createWorkerEngine(wasmBytes);
    const report = await engine.analyzeSnapshot(wire, context);
    const graph = await engine.analyzeRelations(wire, context, queries);
    engine.close();

Dedicated module worker; one in-flight request (no queue). Client
checks bounds before copying into transferable buffers; caller buffers
remain intact. Worker reuses R8a engine and Rust bounds. Busy calls
reject explicitly, transport/timeout closes worker, close rejects
in-flight and later calls. Validation failures need not poison worker.
Timeout is a browser timer, not a hard real-time deadline; background
throttling applies. Worker API is local and nonauthorizing, not a
security sandbox against malicious same-origin code or module bytes.
Caller must trust module provenance. No fallback or network/storage
operations from application code.

Real Chromium CI via Playwright 1.51.0; local fixture HTTP server
with CSP default-src none, script-src self + wasm-unsafe-eval,
worker-src self, connect-src none. Load worker online first; run all
seven paired Python reference fixtures offline with zero observed
requests during computation. This is offline-after-initialization,
not offline cold-start, service worker cache or production deployment.
Checks malformed inputs, bounds, busy rejection, recovery, shutdown,
corrupt module, initialization timeout, and CSP without WASM permission.
No Chromium execution performed in authoring environment; CI pending.
No new Rust dependencies. Playwright/browser build is test-only;
independent toolchain and dependency audit outstanding. Next R8c
review browser artifacts and integration contract, then R9 controlled
release benchmarks and PhiOS read-only integration.

## CI runner compatibility

Run 46201145702 installed Python Playwright 1.51.0 successfully, but
browser installation failed on the ubuntu-latest Ubuntu 26.04 image.
Pin the R8b browser job to ubuntu-24.04 for compatibility with the
existing Playwright pin. Keep Chromium installation and all offline,
CSP, timeout and conformance assertions mandatory. Other jobs and
Rust dependency locks are unchanged. Fresh CI required; this is not
a browser test success claim.
