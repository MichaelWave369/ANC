# ANCHOR Rust Native R8a — read-only WebAssembly

R7c merged ed2b171b8db69aa6fc71db2e17f650c2c65229ad, all 28 workflows passed.
R8a adds an isolated anc-wasm crate using the existing evidence-wire
report functions and wasm-bindgen 0.2.100, with matching pinned CLI.
New workspace candidate lock to be compared/pinned after CI; existing
locks untouched. CLI installation uses its published lock; no audit
or reproducible binary claim. CI builds release wasm32-unknown-unknown
and generates web-target ES module glue. Node 22 executes the actual
WebAssembly module via caller-supplied bytes. No browser execution
claim yet: browser worker/CSP/offline validation is R8b.

    import {createEngine} from "./engine.mjs";
    const engine = await createEngine(wasmBytes);
    const mesh = engine.analyzeSnapshot(wireBytes, contextBytes);
    const graph = engine.analyzeRelations(wireBytes, contextBytes, queryBytes);

All inputs Uint8Array with ordinary ArrayBuffer; wrapper enforces bounds
before the wasm-bindgen copy. Rust repeats bounds checks after crossing
the boundary. Direct low-level exports are not the bounded JS entrypoint.
Context independent, max 32768 bytes, wire 2 MiB, query up to 27 canonical
triples as R7b. Exact decimal strings, digest and all 820 prefixes.
Reports describe unverified observations only; all authority flags false.
One module initialization attempt; failure is explicit, no fallback.
No fetch in wrapper, no network/credentials/replay/settlement exports.
WASM glue can accept URLs at low level but supported wrapper passes
bytes only. Synchronous computation may block UI; use a worker in
browser deployment. No deployment, package publication or production
integration. Caller trusts module provenance. Seven paired fixtures
and 15 negative input cases plus repeated initialization and recovery
controls; compare complete reports against Python R7c and bounded
independent relational oracle. Compile/runtime tests not run locally.

R8b: pin lock, browser worker and real browser conformance.
R9: release-build performance investigation and PhiOS integration.
