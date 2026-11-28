#![forbid(unsafe_code)]
use anc_core::Prefix;
use anc_evidence_wire::{parse_context,parse_snapshot,MAX_CONTEXT,MAX_WIRE};
use anc_pocket_mesh::Flow;
use serde_json::{json,Value};
use std::io::{self,Read};

fn bounded(r:impl Read,max:usize)->Result<Vec<u8>,&'static str>{
    let mut b=Vec::new();
    r.take((max+1) as u64).read_to_end(&mut b).map_err(|_|"input read failed")?;
    if b.len()>max{return Err("input too large");}
    Ok(b)
}
fn flow(f:&Flow)->Value{
    json!({"events":f.events,"known_amount_events":f.known_amount_events,
        "unknown_amount_events":f.unknown_amount_events,"known_amount_sum":f.known_amount_sum.to_string(),
        "reported_delivered":f.reported_delivered,"reported_not_delivered":f.reported_not_delivered,
        "unknown_delivery":f.unknown_delivery})
}
fn run()->Result<Value,&'static str>{
    let args:Vec<_>=std::env::args_os().collect();
    if args.len()!=2{return Err("one independent context file required");}
    let file=std::fs::File::open(&args[1]).map_err(|_|"context file unavailable")?;
    let ctx=parse_context(&bounded(file,MAX_CONTEXT)?)?;
    let obs=parse_snapshot(&bounded(io::stdin().lock(),MAX_WIRE)?,&ctx)?;
    let mut prefixes=vec![Prefix::new(&[])?];
    for a in 1..=9{
        prefixes.push(Prefix::new(&[a])?);
        for b in 1..=9{
            prefixes.push(Prefix::new(&[a,b])?);
            for c in 1..=9{prefixes.push(Prefix::new(&[a,b,c])?);}
        }
    }
    let mut rows=serde_json::Map::new();
    for p in prefixes{
        let a=obs.mesh().query(&p);
        rows.insert(p.to_string(),json!({"capacity":a.capacity,"reported_partial_leaves":a.reported_partial_leaves,
            "unknown_leaves":a.unknown_leaves,"unscoped_leaves":a.unscoped_leaves,
            "internal":flow(&a.internal),"incoming":flow(&a.incoming),"outgoing":flow(&a.outgoing),
            "known_reported_net":a.known_reported_net(),"complete":a.complete()}));
    }
    Ok(json!({"canonical":std::str::from_utf8(obs.canonical()).map_err(|_|"canonical UTF-8 error")?,
        "digest":obs.digest(),"prefixes":rows,"allocated_nodes":obs.mesh().allocated_nodes(),
        "coverage_visits":obs.mesh().coverage_visits(),"event_visits":obs.mesh().event_visits(),
        "authority_granted":obs.authority_granted(),"evidence_verified":obs.evidence_verified(),
        "real_funds":obs.real_funds()}))
}
fn main(){
    match run(){
        Ok(v)=>println!("{v}"),
        Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}
    }
}
