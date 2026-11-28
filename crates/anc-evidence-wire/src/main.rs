#![forbid(unsafe_code)]
use anc_evidence_wire::{parse_context,parse_snapshot,MAX_CONTEXT,MAX_WIRE};
use serde_json::Value;
use anc_evidence_wire::report::snapshot_report;
use std::io::{self,Read};

fn bounded(r:impl Read,max:usize)->Result<Vec<u8>,&'static str>{
    let mut b=Vec::new();
    r.take((max+1) as u64).read_to_end(&mut b).map_err(|_|"input read failed")?;
    if b.len()>max{return Err("input too large");}
    Ok(b)
}
fn run()->Result<Value,&'static str>{
    let args:Vec<_>=std::env::args_os().collect();
    if args.len()!=2{return Err("one independent context file required");}
    let file=std::fs::File::open(&args[1]).map_err(|_|"context file unavailable")?;
    let ctx=parse_context(&bounded(file,MAX_CONTEXT)?)?;
    let obs=parse_snapshot(&bounded(io::stdin().lock(),MAX_WIRE)?,&ctx)?;
    snapshot_report(&obs)
}
fn main(){
    match run(){
        Ok(v)=>println!("{v}"),
        Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}
    }
}
