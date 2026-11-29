// Opt-in integrity-pinned browser entrypoint. Expected digest is supplied
// independently by the trusted host, never by the downloaded binary.
import {createWorkerEngine} from "./worker_client.mjs";
export const INTEGRATION_VERSION="phi369.anc.wasm.r8c.v1";
const MAX_MODULE=16*1024*1024;
export async function createVerifiedWorkerEngine(moduleBytes,{expectedSha256,signal,timeoutMs=30000}={}){
    if(typeof expectedSha256!=="string"||!/^[0-9a-f]{64}$/.test(expectedSha256))
        throw new TypeError("independent lowercase SHA-256 pin required");
    if(signal!==undefined&&!(signal instanceof AbortSignal))throw new TypeError("AbortSignal required");
    if(!Number.isInteger(timeoutMs)||timeoutMs<1||timeoutMs>60000)throw new RangeError("timeout out of range");
    if(signal?.aborted)throw new Error("worker aborted");
    if(!(moduleBytes instanceof Uint8Array)||!(moduleBytes.buffer instanceof ArrayBuffer)||
       !moduleBytes.byteLength||moduleBytes.byteLength>MAX_MODULE)
        throw new TypeError("bounded ordinary Uint8Array required");
    // Snapshot before yielding: never verify one mutable buffer and execute another.
    const module=new Uint8Array(moduleBytes);
    if(!globalThis.crypto?.subtle)throw new Error("Web Crypto unavailable");
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",module)),
        b=>b.toString(16).padStart(2,"0")).join("");
    if(signal?.aborted)throw new Error("worker aborted");
    if(digest!==expectedSha256)throw new Error("module integrity mismatch");
    const engine=await createWorkerEngine(module,{signal,timeoutMs});
    if(signal?.aborted){engine.close();throw new Error("worker aborted");}
    return Object.freeze({
        integrationVersion:INTEGRATION_VERSION,
        version:engine.version,
        moduleSha256:digest,
        projectionVersion:engine.projectionVersion,
        analyzeProjection:engine.analyzeProjection,
        analyzeSnapshot:engine.analyzeSnapshot,
        analyzeRelations:engine.analyzeRelations,
        close:engine.close,
    });
}
