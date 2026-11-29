"""Real Chromium integration integrity and abort lifecycle controls."""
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

def b64(data):return base64.b64encode(data).decode("ascii")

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
    row=next(r for r in json.loads((fixtures/"manifest.json").read_bytes()) if r["name"]=="triangle")
    payload=dict(module=b64(module),pin=pin,**{k:b64((fixtures/row[k]).read_bytes()) for k in ("wire","context","queries")})
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch()
            ctx=browser.new_context()
            page=ctx.new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/browser_fixture.html")
            result=page.evaluate("""async ({module,pin,wire,context,queries})=>{
                const {createVerifiedWorkerEngine:make}=await import("./verified_engine.mjs");
                const {createWorkerEngine:raw}=await import("./worker_client.mjs");
                const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
                const m=decode(module),w=decode(wire),c=decode(context),q=decode(queries);
                const checks=[];
                async function reject(name,fn,match){
                    try{await fn();}catch(e){
                        if(match&&!String(e).includes(match))throw e;
                        checks.push(name);return;
                    }
                    throw new Error("unexpected acceptance "+name);
                }
                await reject("missing_pin",()=>make(m),"pin required");
                await reject("malformed_pin",()=>make(m,{expectedSha256:"A".repeat(64)}),"pin required");
                await reject("wrong_pin",()=>make(m,{expectedSha256:"0".repeat(64)}),"integrity mismatch");
                const altered=m.slice();altered[altered.length-1]^=1;
                await reject("tampered_module",()=>make(altered,{expectedSha256:pin}),"integrity mismatch");
                await reject("invalid_module_type",()=>make("not bytes",{expectedSha256:pin}),"Uint8Array");
                await reject("invalid_timeout",()=>make(m,{expectedSha256:pin,timeoutMs:0}),"timeout");
                await reject("invalid_signal",()=>make(m,{expectedSha256:pin,signal:{}}),"AbortSignal");
                const prior=new AbortController();prior.abort();
                await reject("preaborted",()=>make(m,{expectedSha256:pin,signal:prior.signal}),"aborted");
                const hashing=new AbortController();
                const hashed=make(m,{expectedSha256:pin,signal:hashing.signal});
                hashing.abort();
                await reject("abort_during_hash",()=>hashed,"aborted");
                const initializing=new AbortController();
                const initial=raw(m,{signal:initializing.signal});
                initializing.abort();
                await reject("abort_during_worker_initialization",()=>initial,"aborted");
                const lifetime=new AbortController();
                const mutable=m.slice();
                const making=make(mutable,{expectedSha256:pin,signal:lifetime.signal});
                mutable.fill(0);
                const engine=await making;
                if(engine.moduleSha256!==pin||engine.integrationVersion!=="phi369.anc.wasm.r8c.v1")throw new Error("identity mismatch");
                if(mutable.byteLength!==m.byteLength||mutable.some(x=>x!==0))throw new Error("caller module buffer changed");
                checks.push("verified_snapshot_of_mutable_input");
                const mesh=await engine.analyzeSnapshot(w,c);
                const graph=await engine.analyzeRelations(w,c,q);
                const pending=engine.analyzeSnapshot(w,c);
                const rejection=reject("abort_inflight",()=>pending,"aborted");
                lifetime.abort();await rejection;
                await reject("abort_future_request",()=>engine.analyzeSnapshot(w,c),"closed");
                engine.close();engine.close();
                checks.push("idempotent_close");
                const next=await make(m,{expectedSha256:pin});
                const recovered=await next.analyzeSnapshot(w,c);
                next.close();
                checks.push("fresh_instance_after_abort");
                return {checks,mesh,graph,recovered,moduleSha256:engine.moduleSha256};
            }""",payload)
            expected=json.loads((fixtures/row["mesh"]).read_bytes())
            assert result["mesh"]==result["recovered"]==expected
            assert result["graph"]==json.loads((fixtures/row["relations"]).read_bytes())
            assert result["moduleSha256"]==pin
            ctx.close();browser.close()
    finally:
        server.shutdown();server.server_close();thread.join()
    return dict(schema="phi369.anc.wasm.r8c.v1",checks=result["checks"],
        module_sha256=pin,reference_reports_equal=True,authority_granted=False,
        evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fixtures",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.fixtures,a.root),sort_keys=True,indent=2))
