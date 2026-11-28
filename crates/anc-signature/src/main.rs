#![forbid(unsafe_code)]
//! Offline test harness. Never accepts private keys or makes policy decisions.
use std::io::{self,Read};
use anc_signature::{check_body_signature,MAX_BODY};

fn hex<const N:usize>(s:&str)->Result<[u8;N],&'static str>{
    if s.len()!=N*2 || !s.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b)){
        return Err("invalid lowercase hex");
    }
    let mut out=[0;N];
    for (i,b) in out.iter_mut().enumerate(){
        *b=u8::from_str_radix(&s[i*2..i*2+2],16).map_err(|_|"invalid hex")?;
    }
    Ok(out)
}
fn run()->Result<(),&'static str>{
    let args:Vec<_>=std::env::args_os().collect();
    if args.len()!=3{return Err("public key and signature required");}
    let pk=hex::<32>(args[1].to_str().ok_or("invalid key")?)?;
    let sig=hex::<64>(args[2].to_str().ok_or("invalid signature")?)?;
    let mut body=Vec::new();
    io::stdin().lock().take((MAX_BODY+1) as u64).read_to_end(&mut body).map_err(|_|"read failed")?;
    check_body_signature(&body,&pk,&sig).map_err(|_|"signature check failed")
}
fn main(){
    match run(){
        Ok(())=>println!("SIGNATURE_ONLY authority_granted=false"),
        Err(e)=>{eprintln!("REJECT: {e}");std::process::exit(2);}
    }
}
