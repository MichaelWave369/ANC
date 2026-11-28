// Explicit local ES-module initialization; no URL lookup or fallback.
// Caller owns the module bytes, provenance, independent context and scope.
import init, {api_version, analyze_snapshot, analyze_relations} from "./generated/anc_wasm.js";
const MAX_WIRE = 2 * 1024 * 1024;
const MAX_CONTEXT = 32768;
const MAX_QUERY = 27 * 33 - 1;
const VERSION = "phi369.anc.wasm.r8a.v1";
function bytes(x, limit, empty = false) {
    if (!(x instanceof Uint8Array) || x.byteLength > limit || (!empty && x.byteLength === 0))
        throw new TypeError("bounded Uint8Array required");
    // Reject SharedArrayBuffer views; no cross-thread mutation during copy.
    if (!(x.buffer instanceof ArrayBuffer)) throw new TypeError("ordinary ArrayBuffer required");
    return x;
}
function decode(raw) {
    const report = JSON.parse(raw);
    for (const field of ["authority_granted", "evidence_verified", "real_funds"])
        if (report[field] !== false) throw new Error("unexpected report flags");
    return report;
}
// wasm-bindgen uses a module-level instance; initialization is one-shot.
// A failed initialization is terminal for this module instance.
let started = false;
export async function createEngine(moduleBytes) {
    if (started) throw new Error("engine initialization already attempted");
    const input = bytes(moduleBytes, 16 * 1024 * 1024);
    started = true;
    await init({module_or_path: input.slice()});
    if (api_version() !== VERSION) throw new Error("incompatible WASM API");
    return Object.freeze({
        version: VERSION,
        analyzeSnapshot(wire, context) {
            return decode(analyze_snapshot(bytes(wire, MAX_WIRE), bytes(context, MAX_CONTEXT)));
        },
        analyzeRelations(wire, context, queries = new Uint8Array()) {
            return decode(analyze_relations(bytes(wire, MAX_WIRE), bytes(context, MAX_CONTEXT), bytes(queries, MAX_QUERY, true)));
        },
    });
}
