#![forbid(unsafe_code)]
//! Local differential-test CLI. No network, authority, or publication.
use anc_core::Leaf;
use anc_evidence_wire::{parse_context,parse_snapshot,MAX_CONTEXT,MAX_WIRE};
use serde_json::{json,Value};
use std::io::{self,Read};

fn bounded(r:impl Read,max:usize)->Result<Vec<u8>,&'static str>{
    let mut b=Vec::new();
    r.take((max+1) as u64).read_to_end(&mut b).map_err(|_|"read failed")?;
    if b.len()>max{return Err("input too large");}
    Ok(b)
}
fn path(l:Leaf)->String{l.ancestors()[3].to_string()}
fn run()->Result<Value,&'static str>{
    let args:Vec<_>=std::env::args_os().collect();
    if !(2..=29).contains(&args.len()){return Err("context file and at most 27 triples required");}
    let ctx=parse_context(&bounded(std::fs::File::open(&args[1]).map_err(|_|"context unavailable")?,MAX_CONTEXT)?)?;
    let obs=parse_snapshot(&bounded(io::stdin().lock(),MAX_WIRE)?,&ctx)?;
    let graph=obs.relational()?;
    let s=graph.structure();
    let junctions:Vec<_>=graph.junctions().map(|(&(a,b),j)|json!({
        "payer":path(a),"payee":path(b),"reports":j.reports,
        "unknown_amounts":j.unknown_amounts,"known_sum":j.known_sum.to_string(),
        "times":j.occurrence_times()
    })).collect();
    let mut witnesses=Vec::new();
    for arg in &args[2..]{
        let arg=arg.to_str().ok_or("invalid triple")?;
        let parts:Vec<_>=arg.split(',').collect();
        if parts.len()!=3{return Err("invalid triple");}
        let lookup=|p:&str|ctx.scope.iter().copied().find(|&l|path(l)==p).ok_or("unscoped query");
        let (a,b,c)=(lookup(parts[0])?,lookup(parts[1])?,lookup(parts[2])?);
        witnesses.push(json!({"triple":parts,"times":graph.triangle_witness(a,b,c)?}));
    }
    Ok(json!({"schema":"phi369.anc.relational.r4b.v1","snapshot_digest":obs.digest(),
        "structure":{"scoped_vertices":s.scoped_vertices,"unknown_vertices":s.unknown_vertices,
        "directed_edges":s.directed_edges,"reports":s.reports,"reciprocal_pairs":s.reciprocal_pairs,
        "weak_component_sizes":s.weak_component_sizes,"strong_component_sizes":s.strong_component_sizes,
        "vertices_in_directed_cycles":s.vertices_in_directed_cycles},
        "junctions":junctions,"witnesses":witnesses,"authority_granted":graph.authority_granted(),
        "evidence_verified":obs.evidence_verified(),"real_funds":graph.real_funds()}))
}
fn main(){
    match run(){
        Ok(v)=>println!("{v}"),
        Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}
    }
}
