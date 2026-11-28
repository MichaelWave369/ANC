#![forbid(unsafe_code)]
//! Local fixture CLI. Database path, trust and proposal are trusted inputs.
use anc_evidence::{Trust,decode_hex};
use anc_replay::{Journal,Error};
use serde_json::{json,Value};
use std::{io::{self,Read},path::Path};
fn read(r:impl Read)->Result<Vec<u8>,&'static str>{
    let mut b=Vec::new();
    r.take(16385).read_to_end(&mut b).map_err(|_|"read failed")?;
    if b.len()>16384{return Err("input too large");}Ok(b)
}
fn reason(e:Error)->&'static str{
    match e{
        Error::InvalidEvidence(_)=>"invalid evidence",
        Error::InvalidJournal=> "invalid journal",
        Error::Replay=>"replay",
        Error::Storage(_)=>"storage error",
    }
}
fn run()->Result<Value,&'static str>{
    let a:Vec<_>=std::env::args_os().collect();
    if a.len()==3&&a[1]=="init"{
        Journal::initialize(Path::new(&a[2])).map_err(reason)?;
        return Ok(json!({"status":"JOURNAL_INITIALIZED","authority_granted":false}));
    }
    if a.len()!=5||a[1]!="verify"{return Err("init DB or verify DB TRUST PROPOSAL required");}
    let c:Value=serde_json::from_slice(&read(std::fs::File::open(&a[3]).map_err(|_|"trust file")?)?)
        .map_err(|_|"invalid fixture trust")?;
    let s=|k:&str|c[k].as_str().ok_or("missing trust string");
    let n=|k:&str|c[k].as_u64().ok_or("missing trust integer");
    let trust=Trust{issuer:s("issuer")?,audience:s("audience")?,key_id:s("key_id")?,
        public_key:decode_hex(s("public_key")?)?,not_before:n("not_before")?,
        not_after:n("not_after")?,now:n("now")?,revoked:c["revoked"].as_bool().ok_or("revoked flag")?};
    let proposal=read(std::fs::File::open(&a[4]).map_err(|_|"proposal file")?)?;
    let wire=read(io::stdin().lock())?;
    let mut journal=Journal::open_existing(Path::new(&a[2])).map_err(reason)?;
    // Optional fixture-only claim-time sample; production callers supply a
    // trusted clock callback instead of a value from a request.
    let result=if let Some(claim)=c.get("claim_now"){
        journal.accept_with_clock(&wire,&proposal,&trust,||claim.as_u64().ok_or("clock unavailable"))
    }else{
        journal.accept(&wire,&proposal,&trust)
    }.map_err(reason)?;
    let v=result.advisory();let b=v.binding();
    Ok(json!({"status":"ACCEPTED_LOCAL_EVIDENCE","profile":"restricted-r6c1-utc-ascii",
        "issuer":b.issuer(),"key_id":b.key_id(),"audience":b.audience(),
        "proposal_digest":b.proposal_digest(),"nonce":b.nonce(),
        "posture":v.posture(),"recommended_action":v.recommended_action(),"signal_count":v.signal_count(),
        "replay_checked":result.replay_checked(),"authority_granted":result.authority_granted(),
        "real_funds":result.real_funds()}))
}
fn main(){
    match run(){Ok(v)=>println!("{v}"),Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}}
}
