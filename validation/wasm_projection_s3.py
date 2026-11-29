"""S3 real Chromium projection parity and offline lifecycle checks."""
from __future__ import annotations
import argparse
import base64
import functools
import hashlib
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright
from validation.rust_benchmark_r9a import digest
from validation.economic_mesh_p3 import PREFIXES

def b64(b):return base64.b64encode(b).decode("ascii")

def run(fixtures,root):
    class Handler(SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Content-Security-Policy",
                "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'none'; base-uri 'none'; object-src 'none'")
            self.send_header("Cache-Control","no-store")
            super().end_headers()
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Handler,directory=str(root)))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    module=(root/"generated/anc_wasm_bg.wasm").read_bytes()
    pin=hashlib.sha256(module).hexdigest()
    rows=json.loads((fixtures/"manifest.json").read_bytes())
    expected={};inputs=[]
    for row in rows:
        full=json.loads((fixtures/row["mesh"]).read_bytes())
        queries=[["root"],list(reversed(PREFIXES[1:10])),list(reversed(PREFIXES[-27:]))]
        for i,q in enumerate(queries):
            name=row["name"]+"-"+str(i);selected=sorted(q)
            expected[name]=dict(schema="phi369.anc.snapshot.projection.s1.v1",
                snapshot_digest=full["digest"],requested_prefixes=selected,
                prefixes={k:full["prefixes"][k] for k in selected},projection_complete=False,
                authority_granted=False,evidence_verified=False,real_funds=False)
        inputs.append(dict(name=row["name"],wire=b64((fixtures/row["wire"]).read_bytes()),
            context=b64((fixtures/row["context"]).read_bytes()),queries=queries))
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch();ctx=browser.new_context();page=ctx.new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/browser_fixture.html")
            page.evaluate("""async ({module,pin})=>{
                const {createVerifiedWorkerEngine:make}=await import("./verified_engine.mjs");
                globalThis.decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
                globalThis.lifetime=new AbortController();
                globalThis.engine=await make(decode(module),{expectedSha256:pin,signal:lifetime.signal});
                if(engine.projectionVersion!=="phi369.anc.wasm.s3.v1"||engine.moduleSha256!==pin)
                    throw new Error("projection identity mismatch");
            }""",dict(module=b64(module),pin=pin))
            requests=[]
            ctx.on("request",lambda r:requests.append(r.url))
            ctx.set_offline(True)
            result=page.evaluate("""async inputs=>{
                const enc=s=>new TextEncoder().encode(s);
                const reports={},checks=[];
                async function reject(name,fn,match){
                    try{await fn();}catch(e){
                        if(match&&!String(e).includes(match))throw e;
                        checks.push(name);return;
                    }
                    throw new Error("unexpected acceptance "+name);
                }
                for(const row of inputs){
                    const w=decode(row.wire),c=decode(row.context);
                    for(let i=0;i<row.queries.length;i++){
                        const q=enc(row.queries[i].join("\\n"));
                        reports[row.name+"-"+i]=await engine.analyzeProjection(w,c,q);
                    }
                }
                const row=inputs[0],w=decode(row.wire),c=decode(row.context),q=enc("root");
                for(const [name,bad] of [["empty",new Uint8Array()],["duplicate",enc("root\\nroot")],
                    ["wildcard",enc("root/*")],["trailing_lf",enc("root\\n")],["zero_digit",enc("root/0")],
                    ["non_ascii",new Uint8Array([255])],["oversize",new Uint8Array(297)],
                    ["string","root"]]){
                    await reject(name,()=>engine.analyzeProjection(w,c,bad));
                }
                await reject("invalid_snapshot",()=>engine.analyzeProjection(enc("{}"),c,q));
                const mutable=q.slice(),pending=engine.analyzeProjection(w,c,mutable);
                mutable.fill(0);
                await reject("busy",()=>engine.analyzeProjection(w,c,q),"busy");
                const recovered=await pending;
                if(mutable.byteLength!==q.byteLength||mutable.some(x=>x!==0))
                    throw new Error("caller buffer detached");
                checks.push("copied_query_and_recovery");
                const full=await engine.analyzeSnapshot(w,c);
                const last=engine.analyzeProjection(w,c,q);
                const rejected=reject("abort_inflight",()=>last,"aborted");
                lifetime.abort();await rejected;
                await reject("abort_future",()=>engine.analyzeProjection(w,c,q),"closed");
                engine.close();engine.close();
                return {reports,checks,recovered,full};
            }""",inputs)
            assert result["reports"]==expected
            assert result["recovered"]==expected[rows[0]["name"]+"-0"]
            assert result["full"]==json.loads((fixtures/rows[0]["mesh"]).read_bytes())
            assert not requests,requests
            ctx.close();browser.close()
    finally:
        server.shutdown();server.server_close();thread.join()
    return dict(schema="phi369.anc.wasm.projection.s3.v1",module_sha256=pin,
        comparisons=[dict(case=k,report_sha256=digest(v)) for k,v in sorted(expected.items())],
        checks=result["checks"],offline_requests=len(requests),authority_granted=False,
        evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fixtures",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.fixtures,a.root),sort_keys=True,indent=2))
