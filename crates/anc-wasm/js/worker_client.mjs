// One in-flight request; timeout/transport failure terminates the worker.
// No fallback, unbounded queue or caller-owned buffer detachment.
const VERSION="phi369.anc.wasm.r8a.v1";
const PROJECTION_VERSION="phi369.anc.wasm.s3.v1";
function copyBytes(value,max,empty=false){
    if(!(value instanceof Uint8Array)||!(value.buffer instanceof ArrayBuffer)||
       value.byteLength>max||(!empty&&value.byteLength===0))
        throw new TypeError("bounded ordinary Uint8Array required");
    return new Uint8Array(value);
}
export async function createWorkerEngine(moduleBytes,{timeoutMs=30000,signal}={}){
    if(!Number.isInteger(timeoutMs)||timeoutMs<1||timeoutMs>60000)
        throw new RangeError("timeout out of range");
    if(signal!==undefined&&!(signal instanceof AbortSignal))
        throw new TypeError("AbortSignal required");
    if(signal?.aborted)throw new Error("worker aborted");
    const module=copyBytes(moduleBytes,16*1024*1024);
    const worker=new Worker(new URL("./worker.mjs",import.meta.url),{type:"module"});
    let active=null,closed=false,next=1;
    function close(reason="worker closed"){
        if(closed)return;
        closed=true;signal?.removeEventListener("abort",onAbort);worker.terminate();
        if(active){
            const p=active;active=null;clearTimeout(p.timer);
            p.reject(new Error(reason));
        }
    }
    const onAbort=()=>close("worker aborted");
    signal?.addEventListener("abort",onAbort,{once:true});
    worker.onerror=()=>close("worker transport error");
    worker.onmessageerror=()=>close("worker message decoding error");
    worker.onmessage=({data})=>{
        if(!active||data?.id!==active.id||typeof data.ok!=="boolean"){
            close("unexpected worker response");return;
        }
        const p=active;active=null;clearTimeout(p.timer);
        if(data.ok)p.resolve(data.result);
        else p.reject(new Error(typeof data.error==="string"?data.error:"worker rejected request"));
    };
    function request(op,fields,transfer){
        if(closed)return Promise.reject(new Error("worker closed"));
        if(active)return Promise.reject(new Error("worker busy"));
        if(!Number.isSafeInteger(next)){close();return Promise.reject(new Error("request ID exhausted"));}
        const id=next++;
        return new Promise((resolve,reject)=>{
            const timer=setTimeout(()=>close("worker request timed out"),timeoutMs);
            active={id,resolve,reject,timer};
            try{worker.postMessage({id,op,...fields},transfer);}
            catch{close("worker send failed");}
        });
    }
    function report(op,wire,context,queries){
        // Check busy/closed before allocating copies.
        if(closed)return Promise.reject(new Error("worker closed"));
        if(active)return Promise.reject(new Error("worker busy"));
        try{
            const w=copyBytes(wire,2*1024*1024),c=copyBytes(context,32768);
            const fields={wire:w,context:c},transfer=[w.buffer,c.buffer];
            let selected;
            if(op==="projection"){
                const q=copyBytes(queries,296);
                selected=projectionSelection(q);
                fields.queries=q;transfer.push(q.buffer);
            }
            if(op==="relations"){
                const q=copyBytes(queries,27*33-1,true);
                fields.queries=q;transfer.push(q.buffer);
            }
            return request(op,fields,transfer).then(result=>{
                if(!result||["authority_granted","evidence_verified","real_funds"].some(k=>result[k]!==false)){
                    close("invalid report");throw new Error("invalid report");
                }
                if(op==="projection"&&!validProjection(result,selected)){
                    close("invalid projection report");throw new Error("invalid projection report");
                }
                return result;
            });
        }catch(error){return Promise.reject(error);}
    }
    try{
        if(signal?.aborted)onAbort();
        const identity=await request("init",{module},[module.buffer]);
        if(signal?.aborted||closed)throw new Error("worker closed during initialization");
        if(identity?.version!==VERSION||identity?.projectionVersion!==PROJECTION_VERSION)throw new Error("incompatible worker API");
        return Object.freeze({
            version:VERSION,
            projectionVersion:PROJECTION_VERSION,
            analyzeProjection:(w,c,q)=>report("projection",w,c,q),
            analyzeSnapshot:(w,c)=>report("snapshot",w,c),
            analyzeRelations:(w,c,q=new Uint8Array())=>report("relations",w,c,q),
            close:()=>close(),
        });
    }catch(error){close("initialization failed");throw error;}
}

function projectionSelection(q){
    if(q.some(b=>b>127))throw new TypeError("ASCII projection query required");
    const paths=new TextDecoder("utf-8",{fatal:true}).decode(q).split("\n");
    if(paths.length>27||paths.some(p=>!/^root(?:\/[1-9]){0,3}$/.test(p)||p.includes("\r"))||
       new Set(paths).size!==paths.length)throw new TypeError("invalid projection prefixes");
    return paths.sort();
}
function validProjection(r,selected){
    const keys=["schema","snapshot_digest","requested_prefixes","prefixes","projection_complete",
        "authority_granted","evidence_verified","real_funds"];
    return Object.keys(r).length===keys.length&&keys.every(k=>Object.hasOwn(r,k))&&
        r.schema==="phi369.anc.snapshot.projection.s1.v1"&&
        typeof r.snapshot_digest==="string"&&/^[0-9a-f]{64}$/.test(r.snapshot_digest)&&
        r.projection_complete===false&&Array.isArray(r.requested_prefixes)&&
        r.requested_prefixes.length===selected.length&&
        selected.every((p,i)=>r.requested_prefixes[i]===p)&&
        r.prefixes!==null&&typeof r.prefixes==="object"&&!Array.isArray(r.prefixes)&&
        Object.keys(r.prefixes).length===selected.length&&selected.every(p=>Object.hasOwn(r.prefixes,p));
}
