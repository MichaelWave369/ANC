#![forbid(unsafe_code)]
//! Experimental native P2 wire boundary. Shape validation is not authority.
use anc_core::{Amount, Leaf, MAX_EVENTS, MAX_LEAVES};
use anc_pocket_mesh::{Context, Coverage, Delivery, Event, Mesh};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};
use std::fmt;

pub const MAX_WIRE: usize = 2 * 1024 * 1024;
pub const MAX_CONTEXT: usize = 32768;
const SCHEMA: &str = "phi369.anc.economic-pocket.snapshot.v1";

// serde_json::Value alone silently replaces duplicate object keys.
// Walk every object before any schema interpretation.
struct Strict(Value);
impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Strict;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("JSON with unique object keys")
            }
            fn visit_bool<E: de::Error>(self, x: bool) -> Result<Strict,E> { Ok(Strict(Value::Bool(x))) }
            fn visit_i64<E: de::Error>(self, x: i64) -> Result<Strict,E> { Ok(Strict(Value::Number(x.into()))) }
            fn visit_u64<E: de::Error>(self, x: u64) -> Result<Strict,E> { Ok(Strict(Value::Number(x.into()))) }
            fn visit_f64<E: de::Error>(self, x: f64) -> Result<Strict,E> {
                Number::from_f64(x).map(|n|Strict(Value::Number(n))).ok_or_else(||E::custom("nonfinite number"))
            }
            fn visit_str<E: de::Error>(self,x:&str)->Result<Strict,E>{Ok(Strict(Value::String(x.into())))}
            fn visit_string<E: de::Error>(self,x:String)->Result<Strict,E>{Ok(Strict(Value::String(x)))}
            fn visit_unit<E: de::Error>(self)->Result<Strict,E>{Ok(Strict(Value::Null))}
            fn visit_none<E: de::Error>(self)->Result<Strict,E>{Ok(Strict(Value::Null))}
            fn visit_seq<A: SeqAccess<'de>>(self,mut a:A)->Result<Strict,A::Error>{
                let mut xs=Vec::new();
                while let Some(Strict(x))=a.next_element::<Strict>()?{
                    if xs.len()>=MAX_EVENTS {return Err(de::Error::custom("array too long"));}
                    xs.push(x);
                }
                Ok(Strict(Value::Array(xs)))
            }
            fn visit_map<A: MapAccess<'de>>(self,mut a:A)->Result<Strict,A::Error>{
                let mut m=Map::new();
                while let Some(k)=a.next_key::<String>()?{
                    if m.contains_key(&k) {return Err(de::Error::custom("duplicate object key"));}
                    if m.len()>=9 {return Err(de::Error::custom("object too large"));}
                    let Strict(v)=a.next_value::<Strict>()?;
                    m.insert(k,v);
                }
                Ok(Strict(Value::Object(m)))
            }
        }
        d.deserialize_any(V)
    }
}

fn decode(bytes:&[u8],limit:usize)->Result<Value,&'static str>{
    if bytes.is_empty() || bytes.len()>limit {return Err("invalid wire size");}
    std::str::from_utf8(bytes).map_err(|_|"invalid UTF-8")?;
    serde_json::from_slice::<Strict>(bytes).map(|s|s.0).map_err(|_|"invalid strict JSON")
}
fn object<'a>(v:&'a Value, keys:&[&str])->Result<&'a Map<String,Value>,&'static str>{
    let m=v.as_object().ok_or("object required")?;
    if m.len()!=keys.len() || keys.iter().any(|k|!m.contains_key(*k)) {return Err("incorrect object fields");}
    Ok(m)
}
fn string(v:&Value)->Result<&str,&'static str>{v.as_str().ok_or("string required")}
fn time(v:&Value)->Result<u64,&'static str>{v.as_u64().ok_or("nonnegative integer required")}
fn list(v:&Value,max:usize)->Result<&[Value],&'static str>{
    let a=v.as_array().ok_or("array required")?;
    if a.len()>max {return Err("array too long");}
    Ok(a)
}
fn leaf(v:&Value)->Result<Leaf,&'static str>{
    let b=string(v)?.as_bytes();
    if b.len()!=10 || &b[..5]!=b"root/" || b[6]!=b'/' || b[8]!=b'/'
        || ![b[5],b[7],b[9]].iter().all(|d|(b'1'..=b'9').contains(d)){
        return Err("invalid leaf");
    }
    Leaf::new([b[5]-b'0',b[7]-b'0',b[9]-b'0'])
}

pub fn parse_context(bytes:&[u8])->Result<Context,&'static str>{
    let v=decode(bytes,MAX_CONTEXT)?;
    let m=object(&v,&["window_start","window_end","as_of","pockets"])?;
    Ok(Context{window_start:time(&m["window_start"])?,window_end:time(&m["window_end"])?,
        as_of:time(&m["as_of"])?,scope:list(&m["pockets"],MAX_LEAVES)?.iter().map(leaf)
            .collect::<Result<Vec<_>,_>>()?})
}

#[derive(Debug)]
pub struct Observation {
    canonical: Vec<u8>,
    digest: String,
    mesh: Mesh,
    context: Context,
    coverage: Vec<(Leaf,Coverage)>,
    events: Vec<Event>,
}
impl Observation {
    pub fn canonical(&self)->&[u8]{&self.canonical}
    pub fn digest(&self)->&str{&self.digest}
    pub fn mesh(&self)->&Mesh{&self.mesh}
    /// Optional analysis of the same validated snapshot, never a new input.
    pub fn relational(&self)->Result<anc_relational::Graph,&'static str>{
        anc_relational::Graph::build(&self.context,&self.coverage,&self.events)
    }
    pub fn authority_granted(&self)->bool{false}
    pub fn evidence_verified(&self)->bool{false}
    pub fn real_funds(&self)->bool{false}
}

pub fn parse_snapshot(bytes:&[u8],ctx:&Context)->Result<Observation,&'static str>{
    let mut v=decode(bytes,MAX_WIRE)?;
    let m=object(&v,&["schema","window_start","window_end","as_of","coverage","events"])?;
    if string(&m["schema"])?!=SCHEMA ||
        [time(&m["window_start"])?,time(&m["window_end"])?,time(&m["as_of"])?]
        !=[ctx.window_start,ctx.window_end,ctx.as_of]{return Err("schema or window mismatch");}
    let mut coverage=Vec::new();
    for c in list(&m["coverage"],MAX_LEAVES)?{
        let c=object(c,&["pocket","state"])?;
        let state=match string(&c["state"])?{
            "unknown"=>Coverage::Unknown,"reported_partial"=>Coverage::ReportedPartial,
            _=>return Err("invalid coverage state"),
        };
        coverage.push((leaf(&c["pocket"])?,state));
    }
    let mut events=Vec::new();
    for e in list(&m["events"],MAX_EVENTS)?{
        let e=object(e,&["event_id","payer","payee","occurred_at","observed_at",
            "amount_atomic","delivery","source_ref","source_digest"])?;
        let amount=if e["amount_atomic"].is_null(){None}else{Some(Amount::parse(string(&e["amount_atomic"])?)?)};
        let delivery=match string(&e["delivery"])?{
            "unknown"=>Delivery::Unknown,"reported_delivered"=>Delivery::ReportedDelivered,
            "reported_not_delivered"=>Delivery::ReportedNotDelivered,_=>return Err("invalid delivery"),
        };
        events.push(Event{id:string(&e["event_id"])?.into(),payer:leaf(&e["payer"])?,
            payee:leaf(&e["payee"])?,occurred_at:time(&e["occurred_at"])?,
            observed_at:time(&e["observed_at"])?,amount,delivery,
            source_ref:string(&e["source_ref"])?.into(),source_digest:string(&e["source_digest"])?.into()});
    }
    let mesh=Mesh::build(ctx,&coverage,&events)?;
    // All strings accepted by the schema and typed validation are restricted
    // ASCII. Explicit ordered maps make key ordering independent of features.
    v["coverage"].as_array_mut().ok_or("coverage array required")?
        .sort_by(|a,b|a["pocket"].as_str().cmp(&b["pocket"].as_str()));
    v["events"].as_array_mut().ok_or("events array required")?
        .sort_by(|a,b|a["event_id"].as_str().cmp(&b["event_id"].as_str()));
    fn canonical(v:&Value)->Result<String,&'static str>{
        match v{
            Value::Object(m)=>{
                let sorted:std::collections::BTreeMap<_,_>=m.iter().collect();
                let entries=sorted.into_iter().map(|(k,x)|Ok(format!("{}:{}",
                    serde_json::to_string(k).map_err(|_|"key encode error")?,canonical(x)?)))
                    .collect::<Result<Vec<String>,&'static str>>()?;
                Ok(format!("{{{}}}",entries.join(",")))
            },
            Value::Array(xs)=>Ok(format!("[{}]",xs.iter().map(canonical)
                .collect::<Result<Vec<_>,_>>()?.join(","))),
            _=>serde_json::to_string(v).map_err(|_|"value encode error"),
        }
    }
    let canonical=canonical(&v)?.into_bytes();
    if canonical.len()>MAX_WIRE{return Err("canonical wire too large");}
    let mut h=Sha256::new();
    h.update(SCHEMA.as_bytes());
    h.update([0u8]);
    h.update(&canonical);
    let digest=format!("{:x}",h.finalize());
    Ok(Observation{canonical,digest,mesh,context:ctx.clone(),coverage,events})
}

/// Shared read-only report serialization.
pub mod report;
