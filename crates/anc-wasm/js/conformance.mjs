import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {resolve} from "node:path";
import {createEngine} from "./engine.mjs";

const folder = process.argv[2];
const read = name => readFile(resolve(folder,name));
const json = async name => JSON.parse(await read(name));
const bytes = x => new TextEncoder().encode(x);
const moduleBytes = await readFile(new URL("./generated/anc_wasm_bg.wasm",import.meta.url));
// Verify actual wasm binary, rather than a substituted JS implementation.
assert(WebAssembly.validate(moduleBytes));
const engine = await createEngine(moduleBytes);
assert.equal(engine.version,"phi369.anc.wasm.r8a.v1");
const cases = [];
const rows = await json("manifest.json");
for(const row of rows) {
    const w=await read(row.wire), c=await read(row.context), q=await read(row.queries);
    const m=engine.analyzeSnapshot(w,c), r=engine.analyzeRelations(w,c,q);
    assert.deepEqual(m,await json(row.mesh),row.name);
    assert.deepEqual(r,await json(row.relations),row.name);
    assert.equal(Object.keys(m.prefixes).length,820);
    assert.equal(m.digest,r.snapshot_digest);
    cases.push({name:row.name,digest:m.digest});
}
const row=rows.find(x=>x.name==="triangle");
const w=await read(row.wire), c=await read(row.context), q=await read(row.queries);
const bad=[];
function rejects(name,call) {
    assert.throws(call,err=>typeof err==="string"||err instanceof Error,name);
    bad.push(name);
}
for(const [name,b] of [
    ["empty",bytes("")],["malformed",bytes("{}")],
    ["invalid_utf8",new Uint8Array([255])],["oversized",new Uint8Array(2*1024*1024+1)],
    ["duplicate",bytes(w.toString().replace("{",'{"schema":"bad",'))],
    ["trailing",bytes(w.toString()+" {}")],
]) rejects(name,()=>engine.analyzeSnapshot(b,c));
rejects("bad_context",()=>engine.analyzeSnapshot(w,bytes("{}")));
rejects("large_context",()=>engine.analyzeSnapshot(w,new Uint8Array(32769)));
rejects("string_input",()=>engine.analyzeSnapshot(w.toString(),c));
rejects("unscoped_query",()=>engine.analyzeRelations(w,c,bytes("root/1/1/1,root/1/1/2,root/9/9/9")));
rejects("repeated_query",()=>engine.analyzeRelations(w,c,bytes("root/1/1/1,root/1/1/1,root/1/1/1")));
rejects("query_too_long",()=>engine.analyzeRelations(w,c,new Uint8Array(891)));
rejects("bad_query_encoding",()=>engine.analyzeRelations(w,c,new Uint8Array([255])));
rejects("trailing_query_lf",()=>engine.analyzeRelations(w,c,bytes(q.toString()+"\n")));
rejects("shared_buffer",()=>engine.analyzeSnapshot(new Uint8Array(new SharedArrayBuffer(1)),c));
await assert.rejects(createEngine(moduleBytes));
assert.deepEqual(engine.analyzeSnapshot(w,c),await json(row.mesh),"failure must not poison next report");
console.log(JSON.stringify({schema:engine.version,cases,rejections:bad,
    second_initialization_rejected:true,authority_granted:false,evidence_verified:false,real_funds:false},null,2));
