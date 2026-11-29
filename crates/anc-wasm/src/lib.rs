#![forbid(unsafe_code)]
//! Read-only local WebAssembly reports; no credentials, authority or settlement.
use anc_evidence_wire::{parse_context,parse_snapshot,MAX_CONTEXT,MAX_WIRE,
    report::{snapshot_report,relational_report,parse_projection_query,projected_snapshot_report}};
use wasm_bindgen::prelude::*;

fn snapshot(wire:&[u8],context:&[u8])->Result<anc_evidence_wire::Observation,&'static str>{
    if wire.is_empty()||wire.len()>MAX_WIRE||context.is_empty()||context.len()>MAX_CONTEXT{
        return Err("invalid input bounds");
    }
    let ctx=parse_context(context)?;
    parse_snapshot(wire,&ctx)
}

#[wasm_bindgen]
pub fn api_version()->String{"phi369.anc.wasm.r8a.v1".into()}

#[wasm_bindgen]
pub fn analyze_snapshot(wire:&[u8],context:&[u8])->Result<String,JsValue>{
    let obs=snapshot(wire,context).map_err(JsValue::from_str)?;
    Ok(snapshot_report(&obs).map_err(JsValue::from_str)?.to_string())
}

#[wasm_bindgen]
pub fn analyze_relations(wire:&[u8],context:&[u8],queries:&[u8])->Result<String,JsValue>{
    if queries.len()>27*33-1||!queries.is_ascii(){
        return Err(JsValue::from_str("invalid query bounds"));
    }
    let q=std::str::from_utf8(queries).map_err(|_|JsValue::from_str("invalid query encoding"))?;
    let triples:Vec<&str>=if q.is_empty(){Vec::new()}else{q.split('\n').collect()};
    let obs=snapshot(wire,context).map_err(JsValue::from_str)?;
    Ok(relational_report(&obs,&triples).map_err(JsValue::from_str)?.to_string())
}

#[wasm_bindgen]
pub fn projection_api_version()->String{"phi369.anc.wasm.s3.v1".into()}

#[wasm_bindgen]
pub fn analyze_projection(wire:&[u8],context:&[u8],query:&[u8])->Result<String,JsValue>{
    parse_projection_query(query).map_err(JsValue::from_str)?;
    let obs=snapshot(wire,context).map_err(JsValue::from_str)?;
    Ok(projected_snapshot_report(&obs,query).map_err(JsValue::from_str)?.to_string())
}
