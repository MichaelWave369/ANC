// Dedicated read-only computation worker. No network or storage calls.
import {createEngine} from "./engine.mjs";
let engine=null, initialized=false;
self.onmessage=async ({data})=>{
    const id=data?.id;
    try {
        if(!Number.isSafeInteger(id)||id<1)throw new Error("invalid request ID");
        if(data.op==="init"){
            if(initialized)throw new Error("initialization already attempted");
            initialized=true;
            engine=await createEngine(data.module);
            self.postMessage({id,ok:true,result:{version:engine.version,projectionVersion:engine.projectionVersion}});
            return;
        }
        if(!engine)throw new Error("worker not initialized");
        let result;
        if(data.op==="snapshot")result=engine.analyzeSnapshot(data.wire,data.context);
        else if(data.op==="relations")result=engine.analyzeRelations(data.wire,data.context,data.queries);
        else if(data.op==="projection")result=engine.analyzeProjection(data.wire,data.context,data.queries);
        else throw new Error("unsupported operation");
        self.postMessage({id,ok:true,result});
    }catch(error){
        self.postMessage({id,ok:false,error:String(error).slice(0,256)});
    }
};
