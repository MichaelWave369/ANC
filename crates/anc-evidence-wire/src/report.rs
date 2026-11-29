//! Common read-only R3b report used by CLI and Python bindings.
use anc_core::{Prefix,Leaf};
use anc_pocket_mesh::Flow;
use serde_json::{json,Value};
use crate::Observation;

fn flow(f:&Flow)->Value{
    json!({"events":f.events,"known_amount_events":f.known_amount_events,
        "unknown_amount_events":f.unknown_amount_events,"known_amount_sum":f.known_amount_sum.to_string(),
        "reported_delivered":f.reported_delivered,"reported_not_delivered":f.reported_not_delivered,
        "unknown_delivery":f.unknown_delivery})
}
/// Enumerates the bounded 820-prefix address space, including unknown scope.
pub fn snapshot_report(obs:&Observation)->Result<Value,&'static str>{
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
        rows.insert(p.to_string(),prefix_row(obs,&p));
    }
    Ok(json!({"canonical":std::str::from_utf8(obs.canonical()).map_err(|_|"canonical UTF-8 error")?,
        "digest":obs.digest(),"prefixes":rows,"allocated_nodes":obs.mesh().allocated_nodes(),
        "coverage_visits":obs.mesh().coverage_visits(),"event_visits":obs.mesh().event_visits(),
        "authority_granted":obs.authority_granted(),"evidence_verified":obs.evidence_verified(),
        "real_funds":obs.real_funds()}))
}

fn path(l:Leaf)->String{l.ancestors()[3].to_string()}
fn parse_leaf_path(p:&str)->Result<Leaf,&'static str>{
    let b=p.as_bytes();
    if b.len()!=10||&b[..5]!=b"root/"||b[6]!=b'/'||b[8]!=b'/'||![b[5],b[7],b[9]].iter().all(|d|(b'1'..=b'9').contains(d)){return Err("invalid leaf path");}
    Leaf::new([b[5]-b'0',b[7]-b'0',b[9]-b'0'])
}
/// Shared bounded R4b report. Graph checks distinct, scoped leaves.
pub fn relational_report(obs:&Observation,triples:&[&str])->Result<Value,&'static str>{
    if triples.len()>27||triples.iter().any(|t|t.len()!=32){return Err("invalid triple query bounds");}
    let graph=obs.relational()?;
    relational_report_with_graph(obs,&graph,triples)
}
/// Internal diagnostic seam: build the graph from this observation inside
/// the same crate before timing report materialization.
fn relational_report_with_graph(obs:&Observation,graph:&anc_relational::Graph,triples:&[&str])->Result<Value,&'static str>{
    let s=graph.structure();
    let junctions:Vec<_>=graph.junctions().map(|(&(a,b),j)|json!({
        "payer":path(a),"payee":path(b),"reports":j.reports,
        "unknown_amounts":j.unknown_amounts,"known_sum":j.known_sum.to_string(),
        "times":j.occurrence_times()
    })).collect();
    let mut witnesses=Vec::new();
    for arg in triples{
        let parts:Vec<_>=arg.split(',').collect();
        if parts.len()!=3{return Err("invalid triple");}
        let lookup=|p:&str|parse_leaf_path(p);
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

/// Native-only phase probe. Durations include the specified phase work,
/// not isolated kernel costs. No graph or observation supplied independently.
#[cfg(not(target_arch="wasm32"))]
pub fn profile_report(wire:&[u8],context:&[u8],triples:Option<&[&str]>)
    ->Result<(String,Value),&'static str>{
    use std::time::Instant;
    let start=Instant::now();
    let ctx=crate::parse_context(context)?;
    let context_ns=start.elapsed().as_nanos();
    let start=Instant::now();
    let obs=crate::parse_snapshot(wire,&ctx)?;
    let observation_ns=start.elapsed().as_nanos();
    let mut graph_ns=0u128;
    let (value,report_ns)=if let Some(triples)=triples{
        if triples.len()>27||triples.iter().any(|t|t.len()!=32){return Err("invalid triple query bounds");}
        let start=Instant::now();
        let graph=obs.relational()?;
        graph_ns=start.elapsed().as_nanos();
        let start=Instant::now();
        let value=relational_report_with_graph(&obs,&graph,triples)?;
        (value,start.elapsed().as_nanos())
    }else{
        let start=Instant::now();
        let value=snapshot_report(&obs)?;
        (value,start.elapsed().as_nanos())
    };
    let start=Instant::now();
    let encoded=value.to_string();
    let serialize_ns=start.elapsed().as_nanos();
    // Bounded durations fit u64 on supported hosts; convert explicitly.
    let ns=|n:u128|u64::try_from(n).map_err(|_|"duration overflow");
    Ok((encoded,json!({"context_ns":ns(context_ns)?,
        "observation_ns":ns(observation_ns)?,"graph_build_ns":ns(graph_ns)?,
        "report_ns":ns(report_ns)?,"serialize_ns":ns(serialize_ns)?})))
}

fn prefix_row(obs:&Observation,p:&Prefix)->Value{
    let a=obs.mesh().query(p);
    json!({"capacity":a.capacity,"reported_partial_leaves":a.reported_partial_leaves,
        "unknown_leaves":a.unknown_leaves,"unscoped_leaves":a.unscoped_leaves,
        "internal":flow(&a.internal),"incoming":flow(&a.incoming),"outgoing":flow(&a.outgoing),
        "known_reported_net":a.known_reported_net(),"complete":a.complete()})
}

/// S1 output projection. Validate the whole observation first; never claim
/// a selected aggregate proves coverage or authorizes disclosure.
pub const MAX_PROJECTED_PREFIXES:usize=27;
pub const MAX_PROJECTION_QUERY:usize=MAX_PROJECTED_PREFIXES*11-1;
pub fn parse_projection_query(raw:&[u8])->Result<Vec<Prefix>,&'static str>{
    if raw.is_empty()||raw.len()>MAX_PROJECTION_QUERY||!raw.is_ascii(){
        return Err("invalid projection query bounds");
    }
    let text=std::str::from_utf8(raw).map_err(|_|"invalid query encoding")?;
    let mut prefixes=std::collections::BTreeMap::new();
    for part in text.split('\n'){
        let b=part.as_bytes();
        if b.len()<4||b.len()>10||(b.len()-4)%2!=0||&b[..4]!=b"root"{
            return Err("invalid projection prefix");
        }
        let mut digits=Vec::new();
        for pair in b[4..].chunks_exact(2){
            if pair[0]!=b'/'||!(b'1'..=b'9').contains(&pair[1]){
                return Err("invalid projection prefix");
            }
            digits.push(pair[1]-b'0');
        }
        if prefixes.len()>=MAX_PROJECTED_PREFIXES||prefixes.insert(part,Prefix::new(&digits)?).is_some(){
            return Err("duplicate or excessive projection prefixes");
        }
    }
    Ok(prefixes.into_values().collect())
}

/// Bounded report with no canonical snapshot, raw events or global counters.
/// Snapshot digest is an observation identifier, not an inclusion proof.
pub fn projected_snapshot_report(obs:&Observation,query:&[u8])->Result<Value,&'static str>{
    let selected=parse_projection_query(query)?;
    let mut rows=serde_json::Map::new();
    let mut paths=Vec::new();
    for prefix in selected{
        let path=prefix.to_string();
        rows.insert(path.clone(),prefix_row(obs,&prefix));
        paths.push(path);
    }
    Ok(json!({"schema":"phi369.anc.snapshot.projection.s1.v1","snapshot_digest":obs.digest(),
        "requested_prefixes":paths,"prefixes":rows,"projection_complete":false,
        "authority_granted":false,"evidence_verified":false,"real_funds":false}))
}
