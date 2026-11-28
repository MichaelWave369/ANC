#![forbid(unsafe_code)]
//! R6b: authenticated proposal binding, NOT full signed evidence acceptance.
use anc_core::Amount;
use anc_signature::check_body_signature;
use serde_json::{Map,Value};
use sha2::{Digest,Sha256};

const MAX_WIRE:usize=16384;
const MAX_TIME:u64=253402300799;
const SIGNED:&str="phi369.anc.economic.signed.v1";
const PROPOSAL:&str="phi369.anc.economic.proposal.v1";
const ADVISORY:&str="phi369.anc.economic.advisory.v1";
const RISK:&str="phi369.anc.phishield.advisory.v1";

/// Independent trusted local configuration. Never populate from the envelope.
pub struct Trust<'a>{
    pub issuer:&'a str,
    pub audience:&'a str,
    pub key_id:&'a str,
    pub public_key:[u8;32],
    pub not_before:u64,
    pub not_after:u64,
    pub revoked:bool,
    pub now:u64,
}

#[derive(Debug)]
pub struct BoundSignature{
    digest:String,
    issuer:String,
    audience:String,
    key_id:String,
    nonce:String,
}
impl BoundSignature{
    pub fn proposal_digest(&self)->&str{&self.digest}
    pub fn issuer(&self)->&str{&self.issuer}
    pub fn audience(&self)->&str{&self.audience}
    pub fn key_id(&self)->&str{&self.key_id}
    pub fn nonce(&self)->&str{&self.nonce}
    pub fn full_verifier(&self)->bool{false}
    pub fn replay_checked(&self)->bool{false}
    pub fn authority_granted(&self)->bool{false}
}

fn fields<'a>(v:&'a Value,keys:&[&str])->Result<&'a Map<String,Value>,&'static str>{
    let m=v.as_object().ok_or("object required")?;
    if m.len()!=keys.len()||keys.iter().any(|k|!m.contains_key(*k)){return Err("unexpected fields");}
    Ok(m)
}
fn s(v:&Value)->Result<&str,&'static str>{v.as_str().ok_or("string required")}
fn t(v:&Value)->Result<u64,&'static str>{
    let n=v.as_u64().ok_or("integer required")?;
    if n>MAX_TIME{return Err("time out of range");}Ok(n)
}
fn ident(v:&str,max:usize,proposal:bool)->bool{
    (1..=max).contains(&v.len())&&v.bytes().all(|b|b.is_ascii_alphanumeric()||
        b"._:-".contains(&b)||(proposal&&b==b'/'))
}
fn lowerhex(v:&str,n:usize)->bool{
    v.len()==n&&v.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))
}
pub fn decode_hex<const N:usize>(v:&str)->Result<[u8;N],&'static str>{
    if !lowerhex(v,N*2){return Err("invalid hex");}
    let mut out=[0;N];
    for (i,b) in out.iter_mut().enumerate(){
        *b=u8::from_str_radix(&v[i*2..i*2+2],16).map_err(|_|"invalid hex")?;
    }
    Ok(out)
}
fn ascii_tree(v:&Value)->bool{
    match v{
        Value::String(x)=>x.is_ascii(),
        Value::Object(m)=>m.iter().all(|(k,x)|k.is_ascii()&&ascii_tree(x)),
        Value::Array(xs)=>xs.iter().all(ascii_tree),
        _=>true,
    }
}
fn canonical(v:&Value)->Result<Vec<u8>,&'static str>{
    if !ascii_tree(v){return Err("non-ASCII decoded value");}
    // Explicit lexical object sorting, independent of serde_json map features.
    fn encode(v:&Value)->Result<String,&'static str>{
        match v{
            Value::Object(m)=>{
                let sorted:std::collections::BTreeMap<_,_>=m.iter().collect();
                let entries=sorted.into_iter().map(|(k,x)|Ok(format!("{}:{}",
                    serde_json::to_string(k).map_err(|_|"key encoding")?,encode(x)?)))
                    .collect::<Result<Vec<String>,&'static str>>()?;
                Ok(format!("{{{}}}",entries.join(",")))
            },
            Value::Array(xs)=>Ok(format!("[{}]",xs.iter().map(encode)
                .collect::<Result<Vec<_>,_>>()?.join(","))),
            _=>serde_json::to_string(v).map_err(|_|"value encoding"),
        }
    }
    Ok(encode(v)?.into_bytes())
}
/// Deliberately restricted canonical profile. Byte equality rejects
/// duplicate keys, alternate escaping, whitespace and noncanonical numbers.
/// Python and Rust floating-point spelling can differ; fail closed.
fn parse(bytes:&[u8])->Result<Value,&'static str>{
    if bytes.is_empty()||bytes.len()>MAX_WIRE||!bytes.is_ascii(){return Err("invalid wire bounds");}
    let v:Value=serde_json::from_slice(bytes).map_err(|_|"invalid JSON")?;
    if canonical(&v)?!=bytes{return Err("noncanonical or unsupported encoding");}
    Ok(v)
}

fn proposal_digest(bytes:&[u8],now:u64)->Result<(String,u64),&'static str>{
    let v=parse(bytes)?;
    let m=fields(&v,&["schema","request_id","rail","chain","asset","payer","payee",
        "amount_atomic","quote_digest","operation_digest","expires_at"])?;
    if s(&m["schema"])?!=PROPOSAL{return Err("proposal schema");}
    for k in ["request_id","rail","chain","asset","payer","payee"]{
        if !ident(s(&m[k])?,160,true){return Err("proposal identifier");}
    }
    if !matches!(s(&m["rail"])?,"simulation"|"mpay"|"x402"){return Err("rail");}
    for k in ["quote_digest","operation_digest"]{
        if !lowerhex(s(&m[k])?,64){return Err("proposal digest field");}
    }
    Amount::parse(s(&m["amount_atomic"])?)?;
    let expiry=t(&m["expires_at"])?;
    if now>=expiry{return Err("expired proposal");}
    Ok((format!("{:x}",Sha256::digest(bytes)),expiry))
}

/// Authenticates an exact signed body and binds its outer validity and
/// identifiers to independent context. Risk semantics, risk ISO timestamps
/// and persistent replay remain R6c. No executable authority.
pub fn bind(wire:&[u8],proposal:&[u8],trust:&Trust<'_>)->Result<BoundSignature,&'static str>{
    if trust.revoked||trust.now>MAX_TIME||trust.not_after>MAX_TIME||
        trust.not_before>=trust.not_after||
        !ident(trust.issuer,128,false)||!ident(trust.audience,128,false)||!ident(trust.key_id,128,false){
        return Err("invalid trust configuration");
    }
    let (digest,proposal_expiry)=proposal_digest(proposal,trust.now)?;
    let env=parse(wire)?;
    let e=fields(&env,&["body","signature"])?;
    let b=fields(&e["body"],&["schema","issuer","key_id","audience","nonce","issued_at","expires_at","advisory"])?;
    if s(&b["schema"])?!=SIGNED||s(&b["issuer"])?!=trust.issuer||
        s(&b["key_id"])?!=trust.key_id||s(&b["audience"])?!=trust.audience{
        return Err("identity mismatch");
    }
    let nonce=s(&b["nonce"])?;
    if !lowerhex(nonce,32){return Err("invalid nonce");}
    let start=t(&b["issued_at"])?;let end=t(&b["expires_at"])?;
    if !(trust.not_before<=start&&start<=trust.now&&trust.now<end&&
        end<=trust.not_after&&end<=proposal_expiry&&end-start<=120){
        return Err("invalid signed window");
    }
    let a=fields(&b["advisory"],&["schema","proposal_digest","risk","authority_granted"])?;
    if s(&a["schema"])?!=ADVISORY||s(&a["proposal_digest"])?!=digest||
        a["authority_granted"]!=Value::Bool(false){return Err("advisory binding");}
    let r=fields(&a["risk"],&["schema","request_id","scope","posture","recommended_action",
        "signal_count","weakest_face","weakest_face_score","anchor_integrity","observed_at",
        "not_after","authority_granted"])?;
    if s(&r["schema"])?!=RISK||s(&r["request_id"])?!=digest||s(&r["scope"])?!="pre_service"||
        r["authority_granted"]!=Value::Bool(false){return Err("risk binding");}
    // These are shape checks only. No interpretation of risk or timestamps.
    for k in ["posture","recommended_action","weakest_face","observed_at","not_after"]{
        if s(&r[k])?.is_empty(){return Err("missing risk string");}
    }
    if r["signal_count"].as_u64().filter(|n|*n<=1_000_000).is_none(){
        return Err("signal count");
    }
    for k in ["weakest_face_score","anchor_integrity"]{
        if r[k].as_f64().filter(|n|n.is_finite()&&(0.0..=1.0).contains(n)).is_none(){
            return Err("risk score");
        }
    }
    let signature=decode_hex::<64>(s(&e["signature"])?)?;
    check_body_signature(&canonical(&e["body"])?,&trust.public_key,&signature)
        .map_err(|_|"signature rejected")?;
    Ok(BoundSignature{digest,issuer:trust.issuer.into(),audience:trust.audience.into(),
        key_id:trust.key_id.into(),nonce:nonce.into()})
}

/// R6c1: complete nested semantics for the restricted UTC wire profile.
pub mod semantics;
