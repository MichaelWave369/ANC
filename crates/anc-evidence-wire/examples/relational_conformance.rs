#![forbid(unsafe_code)]
//! Local differential-test CLI. No network, authority, or publication.
use anc_evidence_wire::{parse_context,parse_snapshot,MAX_CONTEXT,MAX_WIRE};
use serde_json::Value;
use anc_evidence_wire::report::relational_report;
use std::io::{self,Read};

fn bounded(r:impl Read,max:usize)->Result<Vec<u8>,&'static str>{
    let mut b=Vec::new();
    r.take((max+1) as u64).read_to_end(&mut b).map_err(|_|"read failed")?;
    if b.len()>max{return Err("input too large");}
    Ok(b)
}
fn run()->Result<Value,&'static str>{
    let args:Vec<_>=std::env::args_os().collect();
    if !(2..=29).contains(&args.len()){return Err("context file and at most 27 triples required");}
    let ctx=parse_context(&bounded(std::fs::File::open(&args[1]).map_err(|_|"context unavailable")?,MAX_CONTEXT)?)?;
    let obs=parse_snapshot(&bounded(io::stdin().lock(),MAX_WIRE)?,&ctx)?;
    let triples=args[2..].iter().map(|a|a.to_str().ok_or("invalid triple")).collect::<Result<Vec<_>,_>>()?;
    relational_report(&obs,&triples)
}
fn main(){
    match run(){
        Ok(v)=>println!("{v}"),
        Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}
    }
}
