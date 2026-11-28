#![forbid(unsafe_code)]
//! Local fixture CLI: config and proposal must come from a trusted caller.
use anc_evidence::{decode_hex,Trust};
use anc_evidence::semantics::validate;
use serde_json::{json,Value};
use std::io::{self,Read};
fn read(r:impl Read)->Result<Vec<u8>,&'static str>{
    let mut b=Vec::new();r.take(16385).read_to_end(&mut b).map_err(|_|"read failed")?;
    if b.len()>16384{return Err("input too large");}Ok(b)
}
fn run()->Result<Value,&'static str>{
    let args:Vec<_>=std::env::args_os().collect();
    if args.len()!=3{return Err("independent trust and proposal files required");}
    let c:Value=serde_json::from_slice(&read(std::fs::File::open(&args[1]).map_err(|_|"trust file")?)?)
        .map_err(|_|"invalid fixture trust")?;
    let s=|k:&str|c[k].as_str().ok_or("missing trust string");
    let n=|k:&str|c[k].as_u64().ok_or("missing trust integer");
    let trust=Trust{issuer:s("issuer")?,audience:s("audience")?,key_id:s("key_id")?,
        public_key:decode_hex(s("public_key")?)?,not_before:n("not_before")?,
        not_after:n("not_after")?,now:n("now")?,revoked:c["revoked"].as_bool().ok_or("revoked flag")?};
    let proposal=read(std::fs::File::open(&args[2]).map_err(|_|"proposal file")?)?;
    let v=validate(&read(io::stdin().lock())?,&proposal,&trust)?;
    let r=v.binding();
    Ok(json!({"status":"VALIDATED_ADVISORY_ONLY","proposal_digest":r.proposal_digest(),
        "issuer":r.issuer(),"audience":r.audience(),"key_id":r.key_id(),"nonce":r.nonce(),
        "posture":v.posture(),"recommended_action":v.recommended_action(),"signal_count":v.signal_count(),
        "full_verifier":v.full_verifier(),"replay_checked":v.replay_checked(),
        "authority_granted":r.authority_granted(),"real_funds":false}))
}
fn main(){
    match run(){Ok(v)=>println!("{v}"),Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}}
}
