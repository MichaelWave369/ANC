"""Real Chromium conformance under CSP; local fixture server only."""
from __future__ import annotations
import argparse
import base64
import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

def b64(data):return base64.b64encode(data).decode("ascii")
def run(fixtures,root):
    class Handler(SimpleHTTPRequestHandler):
        def end_headers(self):
            # Negative-control document denies WASM compilation. The worker
            # script receives the same policy via its own URL in that test.
            deny=self.server.deny
            scripts="'self'" if deny else "'self' 'wasm-unsafe-eval'"
            self.send_header("Content-Security-Policy",
                f"default-src 'none'; script-src {scripts}; worker-src 'self'; connect-src 'none'; base-uri 'none'; object-src 'none'")
            self.send_header("Cache-Control","no-store")
            super().end_headers()
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(("127.0.0.1",0),functools.partial(Handler,directory=str(root)))
    server.deny=False
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f"http://127.0.0.1:{server.server_port}/browser_fixture.html"
    module=b64((root/"generated/anc_wasm_bg.wasm").read_bytes())
    rows=json.loads((fixtures/"manifest.json").read_bytes())
    def payload(row):
        return [b64((fixtures/row[k]).read_bytes()) for k in ("wire","context","queries")]
    cases=[];checks=[]
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch()
            ctx=browser.new_context()
            page=ctx.new_page()
            page.goto(url)
            page.evaluate("""async m=>{
                const {createWorkerEngine}=await import("./worker_client.mjs");
                globalThis.decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
                globalThis.makeEngine=createWorkerEngine;
                globalThis.moduleBytes=decode(m);
                globalThis.engine=await makeEngine(moduleBytes);
            }""",module)
            assert page.evaluate("engine.version")=="phi369.anc.wasm.r8a.v1"
            # All scripts/module bytes already loaded; no offline reload claim.
            ctx.set_offline(True)
            requests=[]
            ctx.on("request",lambda r:requests.append(r.url))
            for row in rows:
                actual=page.evaluate("""async ([w,c,q])=>{
                    const wire=decode(w),context=decode(c),queries=decode(q);
                    const mesh=await engine.analyzeSnapshot(wire,context);
                    const graph=await engine.analyzeRelations(wire,context,queries);
                    if(wire.byteLength===0||context.byteLength===0)throw new Error("caller buffers detached");
                    return {mesh,graph};
                }""",payload(row))
                assert actual["mesh"]==json.loads((fixtures/row["mesh"]).read_bytes()),row["name"]
                assert actual["graph"]==json.loads((fixtures/row["relations"]).read_bytes()),row["name"]
                cases.append(dict(name=row["name"],digest=actual["mesh"]["digest"]))
            row=next(x for x in rows if x["name"]=="triangle")
            checks=page.evaluate("""async ([w,c,q])=>{
                const wire=decode(w),context=decode(c),queries=decode(q),passed=[];
                async function reject(name,fn,match){
                    try{await fn();}catch(e){
                        if(match&&!String(e).includes(match))throw e;
                        passed.push(name);return;
                    }
                    throw new Error("unexpected acceptance "+name);
                }
                await reject("invalid_snapshot",()=>engine.analyzeSnapshot(decode("e30="),context));
                await reject("oversized",()=>engine.analyzeSnapshot(new Uint8Array(2097153),context));
                await reject("wrong_type",()=>engine.analyzeSnapshot("bad",context));
                await reject("invalid_context",()=>engine.analyzeSnapshot(wire,decode("e30=")));
                await reject("invalid_query",()=>engine.analyzeRelations(wire,context,new Uint8Array([255])));
                const pending=engine.analyzeSnapshot(wire,context);
                await reject("busy",()=>engine.analyzeSnapshot(wire,context),"busy");
                await pending;
                if((await engine.analyzeRelations(wire,context,queries)).authority_granted!==false)
                    throw new Error("authority changed");
                passed.push("recovery");
                const interrupted=engine.analyzeSnapshot(wire,context);
                const rejection=reject("shutdown_inflight",()=>interrupted,"closed");
                engine.close();
                await rejection;
                await reject("shutdown_new_request",()=>engine.analyzeSnapshot(wire,context),"closed");
                return passed;
            }""",payload(row))
            assert not requests,requests
            ctx.close()
            # Fresh online context, policy omits wasm-unsafe-eval in both
            # document and worker. Explicit initialization must reject.
            server.deny=True
            negative=browser.new_context()
            page=negative.new_page();page.goto(url)
            denied=page.evaluate("""async m=>{
                const {createWorkerEngine}=await import("./worker_client.mjs");
                const b=Uint8Array.from(atob(m),c=>c.charCodeAt(0));
                try{const e=await createWorkerEngine(b,{timeoutMs:10000});e.close();return false;}
                catch(e){return true;}
            }""",module)
            assert denied,"WASM unexpectedly initialized under restrictive CSP"
            negative.close()
            server.deny=False
            # Separate online context validates corrupt module and timeout.
            extra=browser.new_context()
            page=extra.new_page();page.goto(url)
            controls=page.evaluate("""async m=>{
                const {createWorkerEngine}=await import("./worker_client.mjs");
                const b=Uint8Array.from(atob(m),c=>c.charCodeAt(0));
                async function reject(input,options){
                    try{const e=await createWorkerEngine(input,options);e.close();return false;}
                    catch(e){return true;}
                }
                return {corrupt_module:await reject(new Uint8Array([1,2,3]),{timeoutMs:10000}),
                    timeout:await reject(b,{timeoutMs:1})};
            }""",module)
            assert all(controls.values()),controls
            extra.close();browser.close()
    finally:
        server.shutdown();server.server_close();thread.join()
    return dict(schema="phi369.anc.wasm.r8b.browser.v1",cases=cases,checks=checks,
        offline_requests=0,csp_negative_rejected=True,initialization_controls=controls,
        authority_granted=False,evidence_verified=False,real_funds=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--fixtures",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.fixtures,a.root),sort_keys=True,indent=2))
