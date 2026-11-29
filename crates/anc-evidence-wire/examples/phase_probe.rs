#![forbid(unsafe_code)]
use anc_evidence_wire::{MAX_CONTEXT,MAX_WIRE,report::profile_report};
use serde_json::{json,Value};
use std::{io::Read,path::Path};

fn bounded(path:&Path,max:usize)->Result<Vec<u8>,&'static str>{
    let file=std::fs::File::open(path).map_err(|_|"fixture unavailable")?;
    let mut b=Vec::new();
    file.take((max+1) as u64).read_to_end(&mut b).map_err(|_|"fixture read failed")?;
    if b.len()>max{return Err("fixture too large");}Ok(b)
}
fn run()->Result<Value,&'static str>{
    let a:Vec<_>=std::env::args_os().collect();
    if a.len()!=5{return Err("operation, wire, context, queries required");}
    let wire=bounded(Path::new(&a[2]),MAX_WIRE)?;
    let context=bounded(Path::new(&a[3]),MAX_CONTEXT)?;
    let queries=bounded(Path::new(&a[4]),27*33-1)?;
    let text=std::str::from_utf8(&queries).map_err(|_|"invalid queries")?;
    if !text.is_ascii(){return Err("invalid queries");}
    let triples:Vec<_>=if text.is_empty(){vec![]}else{text.split('\n').collect()};
    let op=if a[1]=="snapshot"{None}else if a[1]=="relations"{Some(triples.as_slice())}
        else{return Err("unknown operation");};
    let (first,_)=profile_report(&wire,&context,op)?;
    let (_,_) = profile_report(&wire,&context,op)?;
    let mut samples=Vec::new();
    for _ in 0..6{
        let (output,phases)=profile_report(&wire,&context,op)?;
        if output!=first{return Err("report changed");}
        samples.push(phases);
    }
    Ok(json!({"report":serde_json::from_str::<Value>(&first).map_err(|_|"report decode")?,
        "samples":samples,"debug_assertions":cfg!(debug_assertions)}))
}
fn main(){
    match run(){Ok(v)=>println!("{v}"),Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}}
}
